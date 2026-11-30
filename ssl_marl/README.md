# ssl_marl

Ambientes de aprendizado por reforço (PettingZoo) para a RoboCup SSL Divisão B, rodando
direto sobre o simulador da ER-Force (`../simulator`), sem rede e sem ROS.

- Diário de pesquisa (experimentos, resultados, decisões): [docs/DIARIO.md](docs/DIARIO.md)
- Página com a arquitetura e os diagramas: https://claude.ai/artifact/LCGZ5taknEgetDGm988Goi (privada; compartilhe pelo menu Share)

## Como funciona, em uma frase

O núcleo C++ do simulador da ER-Force é compilado como módulo Python (`erforce_sim`, via
pybind11); o ambiente chama `set_commands` / `step(0.02)` / `robots()` / `ball()` como
funções, avança a física em sub-passos de 5 ms o mais rápido que a CPU deixa e devolve o
estado em arrays numpy.

```
treino / avaliação / viewer
        │ reset() · step({agente: ação})
tarefas (go_to_ball, kick_to_goal) ── definem cena inicial e recompensa
        │
SSLBaseEnv (PettingZoo) ── observação, ação → comando, percepção, dinâmica
        │ set_commands · step · robots · ball · teleport_* · set_team_specs
erforce_sim.so (SimCore, pybind11)  ← fronteira Python/C++
        │ handleSimulatorTick(5 ms)
simulador ER-Force (Bullet)
```

## Instalação

```bash
# 1. módulo Python do simulador (uma vez; ~minutos na primeira, ~20 s depois)
cd ~/TCC
cmake -S simulator -B simulator/build-py -DBUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build simulator/build-py --target erforce_sim -j6

# 2. dependências Python
pip install numpy gymnasium pettingzoo torch tensorboard pillow pygame PyQt6 pytest
```

O `ssl_marl/sim.py` procura o `erforce_sim*.so` em `simulator/build-py/python` (ou em
`$ERFORCE_SIM_PATH`).

> **Cuidado:** não recompile o módulo enquanto um treino estiver *começando*: processos novos
> carregam o `.so` do disco. Treinos já em andamento não são afetados.

## Uso rápido

Todos os comandos a partir de `ssl_marl/`.

```bash
# treinar (GPU automática se houver; logs em runs/<nome>)
python3 -m ssl_marl.training.ppo --task go_to_ball --total-steps 1000000 --run-name gtb
python3 -m ssl_marl.training.ppo --task kick_to_goal --init-from runs/gtb/best.pt --run-name kick

# treino longo em segundo plano (recomendado)
nohup python3 -m ssl_marl.training.ppo ... > logs/<nome>.log 2>&1 &

# avaliar (determinístico, 200 episódios, com as opções do ambiente que quiser)
python3 -m ssl_marl.training.evaluate runs/kick/best.pt --episodes 200 \
    --env-kwargs '{"perception":"realistic"}'

# viewer ao vivo (campo e robôs do TAURA, PyQt6)
python3 -m ssl_marl.viz.viewer --task kick_to_goal runs/kick/best.pt \
    --env-kwargs '{"perception":"realistic"}'

# testar no simulador completo, pela rede (SSL-Vision + comandos UDP, como um time real)
../simulator/build/bin/simulator-cli -g 2023B --realism Realistic --robots-per-team 1 --localhost &
python3 -m ssl_marl.deploy.bridge runs/kick/best.pt --task kick_to_goal --episodes 30

# curvas de treino
tensorboard --logdir runs --host 127.0.0.1 --port 6006

# testes
python3 -m pytest -q tests
```

Viewer: Espaço pausa · R reinicia · N avança um passo (pausado) · +/- velocidade ·
D determinístico/amostrado · G mostra/esconde a bola "vista" pela política · arrastar bola
ou robô com o mouse para reposicionar.

Ao rodar **várias avaliações em paralelo**, use `OMP_NUM_THREADS=1`; ao rodar **dois treinos
ao mesmo tempo**, limite as threads do torch (`OMP_NUM_THREADS=2`) ou use a GPU, senão os
processos disputam a CPU e tudo fica muito lento.

## Tarefas

| Tarefa | Objetivo | Fim do episódio |
|---|---|---|
| `go_to_ball` | levar a bola até o dribbler | bola no dribbler (sucesso), bola fora (com bola em movimento), tempo (8 s) |
| `kick_to_goal` | ir até a bola e chutar no gol (+x) | gol, gol contra, bola fora, tempo (10 s) |

Recompensas em `envs/go_to_ball.py` e `envs/kick_to_goal.py` (aproximação e alinhamento com
a bola por *potential shaping*, progresso da bola até o gol, bônus de sucesso, penalidade de
energia).

## Observação e ação

**Ação** (por robô, em [-1, 1]): `[frente, lado, giro, chute]` (+ `dribbler` se
`use_dribbler`). Frente/lado × `max_v` m/s no referencial do robô, giro × 6 rad/s; chute > 0
dispara (força fixa ou variável, ver opções). Aplicada a cada 20 ms.

**Observação** (referencial do próprio robô, cada time vê o campo atacando +x):

| Valores | Conteúdo |
|---|---|
| 4 | pose própria: x, y, sin θ, cos θ |
| 3 | velocidade própria: frente, lado, giro |
| 8 | bola: posição e velocidade relativas, distância, sin/cos do ângulo, bola no dribbler |
| 4 | gol adversário e gol próprio, relativos |
| 4 | última ação |
| 4 por robô | outros robôs: posição e velocidade relativas |
| 4 × (`action_history` − 1) | ações mais antigas (no fim do vetor) |
| 1 | limite de velocidade do episódio (se `observe_max_v`) |

Os valores extras ficam sempre **no fim**: modelos antigos continuam válidos e
`--init-from` amplia a entrada da rede automaticamente (pesos novos começam em zero).

## Opções do ambiente (`--env-kwargs`)

Todas desligadas por padrão.

| Opção | O que faz |
|---|---|
| `perception` | modelo de visão + tracker só na observação: `"realistic"` (atraso 45 ms, ruído, perdas, bola oculta perto de robôs, valores do `Realistic.txt` da ER-Force) ou `"randomized"` (atraso 0–70 ms, ruído maior), ou dict com valores próprios. Ver `perception.py` |
| `action_history` | quantas ações passadas a rede vê (padrão 1) |
| `kick_mode` | `"fixed"` (sempre `kick_speed`, 5 m/s) ou `"variable"` (saída do chute escolhe 1–6,5 m/s, `kick_range`) |
| `kick_speed_noise` | variação relativa da força real do chute (ex.: 0.1 = ±10%) |
| `max_v_range` / `observe_max_v` | limite de velocidade sorteado por episódio e informado à rede |
| `dynamics` | modelo do robô sorteado por episódio: `"randomized"` (aceleração/frenagem ×0,5–1,3, massa ×0,8–1,4, dribbler, chutador 4–6,5 m/s), ou dict de faixas. Ver `dynamics.py` |
| `realism` | realismo interno do simulador ER-Force (`"None"`, `"Realistic"`, …): perda/atraso de comando, dribbler |
| `ball_speed_range` / `ball_keep_inside` | (`go_to_ball`) bola começa rolando; `ball_keep_inside=false` permite bolas que sairiam do campo |
| `n_blue`, `n_yellow`, `max_steps`, `max_v`, pesos da recompensa, … | ver construtores em `envs/` |

## Estrutura

```
ssl_marl/
  sim.py              carrega o erforce_sim.so; índices das colunas de estado
  perception.py       visão + tracker (atraso, ruído, perdas, bola oculta)
  dynamics.py         sorteio do modelo dinâmico do robô
  geometry.py         rotações 2D
  envs/base.py        SSLBaseEnv (PettingZoo ParallelEnv)
  envs/go_to_ball.py  tarefa 1 (bola parada ou em movimento)
  envs/kick_to_goal.py tarefa 2
  training/ppo.py     ator-crítico + PPO (parâmetros compartilhados entre robôs)
  training/vec_env.py processos de ambiente (fork, sem torch)
  training/evaluate.py avaliação e GIF
  training/export_onnx.py exporta a política
  deploy/bridge.py    ponte para o simulator-cli (SSL-Vision → política → UDP)
  viz/viewer.py       viewer ao vivo
  viz/field/          FieldWidget e caras dos robôs, copiados do TAURA (sem ROS)
tests/test_envs.py
../simulator/src/python/erforce_sim.cpp   binding pybind11 (SimCore)
```
