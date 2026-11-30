# Diário de pesquisa — ssl_marl

Registro em ordem cronológica do que foi feito, por quê, com que configuração e o que deu.
Cada experimento tem o nome do run (`runs/<nome>`, com `config.json` e logs do TensorBoard)
para poder ser reproduzido.

Métrica principal: **taxa de sucesso** em 200 episódios de avaliação determinística
(`training/evaluate.py`, sementes 12345…12544), salvo indicação. Os números de *treino*
(log do PPO) usam ações amostradas e outras sementes e não são diretamente comparáveis.

Máquina: notebook, 14 núcleos, ~7,7 GB de RAM, RTX 3050 Laptop (4 GB).

---

## 2026-11-30

### Decisão de escopo
- Ideia inicial: algo no estilo MaMuJoCo + PettingZoo. Conclusão: o MaMuJoCo divide **um**
  robô entre vários agentes; o que se quer (vários robôs jogando) é mais próximo do rSoccer.
- Base: o simulador da ER-Force já portado em `simulator/`, em vez do TAURA-Framework (ROS2),
  para ter um laço de treino rápido e sem rede.
- Divisão B. Currículo: (1) ir até a bola → (2) ir e chutar no gol → depois goleiro, 2×2.

### Binding do simulador (`simulator/src/python/erforce_sim.cpp`)
- `SimCore` cria o `Simulator` da ER-Force com um `Timer` próprio e avança
  `handleSimulatorTick` em sub-passos de 5 ms quando o Python chama `step(dt)`.
- Comandos entram por `handleRadioCommands` (mesma mensagem `local_velocity` do rádio real);
  estado sai de `currentState()` direto para numpy; geração de pacotes de visão desligada;
  GIL liberado no `step`.
- Diferença para o trabalho de mestrado (`multi-agent-attention-masters-soccer-integrated`):
  lá o ambiente falava com o `simulator-cli` por UDP e lia o estado por multicast SSL-Vision,
  preso ao tempo real. Aqui não há rede nem relógio de parede.

### Tarefa 1 — ir até a bola (`smoke`, `smoke16`)
- Recompensa: +10·(aproximação) +1·(alinhamento do dribbler) −0,002·|a|² +10 no sucesso.
- **100% de sucesso em ~40 mil passos.** Comportamento conferido por GIF (cruza o campo a
  ~2,2 m/s e encosta a bola no dribbler).
- Por que foi rápido: observação egocêntrica (a tarefa vira quase linear), recompensa densa,
  ambiente fácil (um robô, campo vazio, estado perfeito), muitos dados em paralelo.

### Problema: travamento da máquina
- Um teste com 64 ambientes em 16 processos derrubou o VS Code (sessão perdida).
- Causa medida: com `forkserver`, cada processo reimportava o script principal e carregava o
  PyTorch inteiro (~300 MB cada) → >5 GB.
- Correção: código dos processos em `training/vec_env.py` (sem torch) e `fork`; 8 ambientes
  por processo. Resultado: **~800 MB no total** e **2.400–3.600 passos/s** com 64 ambientes
  (antes ~1.700).

### Viewer com o campo do TAURA
- `viz/viewer.py` usa o `FieldWidget` e as caras dos robôs do visualizer do TAURA,
  **copiados** para `viz/field/` (commit `a990761`), sem dependência de TAURA/ROS.
- Conflito resolvido: o simulador carrega o Qt6 do sistema e o PyQt6 traz o Qt 6.10; o
  PyQt6 precisa ser importado antes (por isso o `ssl_marl/__init__.py` é preguiçoso).

### Tarefa 2 — chutar no gol (`kick_v1`)
- Parte dos pesos da tarefa 1 (`--init-from runs/smoke16/best.pt`), 3 M passos.
- **90% de gols no fim do treino; 81,5% na avaliação.**
- Ressalva: o chute é "saída > 0 dispara a 5 m/s"; parte do sucesso pode vir de chutar quase
  sempre que encosta na bola alinhado ao gol.

### Estudo: o modelo funciona com visão realista?
Criado `perception.py`: atraso com interpolação, ruído, perdas de detecção, bola oculta perto
de robôs, tracker por diferença de posições + média móvel, perda do bit IR. Só a observação
muda; recompensa e eventos usam o estado verdadeiro. Valores do preset `realistic` vêm do
`config/simulator-realism/Realistic.txt` da ER-Force (atraso 35 + 10 ms, ruído ~1,3 mm,
5% de bola perdida etc.). Atraso medido no ambiente: ~45 ms (~9 cm a 2 m/s).

| Cenário | go_to_ball (`smoke16`) | kick_to_goal (`kick_v1`) |
|---|---|---|
| Ideal | 100% | 81,5% |
| Só atraso 45 ms | 100% | 33,5% |
| Ruído e perdas, sem atraso | 100% | 82,5% |
| Visão realista completa | 100% | 28,5% |
| Visão + robô realistas (`realism="Realistic"`) | 100% | 28,5% |

**Conclusão:** quase toda a queda vem do **atraso**; ruído e perdas quase não importam.
Ir até a bola é robusto (corrige no caminho); o chute precisa de alinhamento no contato.

### Treino com percepção variável (`kick_v2_percep`)
- `perception="randomized"` (atraso 0–70 ms por episódio, ruído e perdas maiores), a partir
  do `kick_v1`, 3 M passos. No treino subiu de ~40% para ~62% e desacelerou.

| Cenário | kick_v1 | **kick_v2** (`best.pt`) |
|---|---|---|
| Ideal | 81,5% | 65,5% |
| Só atraso 45 ms | 33,5% | **61,0%** |
| Visão realista | 28,5% | **59,5%** |
| Visão + robô realistas | 28,5% | **50,5%** |

**Conclusão:** robustez ao atraso dobrou o sucesso com visão realista, ao custo de ~16 pontos
no caso ideal. Hipótese: sem memória, a rede não sabe qual é o atraso do episódio.

### Histórico de ações (`kick_v3_hist`)
- `action_history=3`: as duas ações anteriores entram no fim da observação (31 valores).
- `--init-from` agora amplia a primeira camada de modelos menores com pesos zero
  (`widen_inputs`): a rede ampliada dá exatamente a mesma saída da original.
- Mesmas configurações do v2, a partir do `kick_v1` → a comparação v2 × v3 isola o efeito do
  histórico.

| Cenário | v2 `best` | v2 `model` (final) | v3 `best` | v3 `model` (final) |
|---|---|---|---|---|
| Ideal | 65,5% | 69,5% | 67,5% | **74,0%** |
| Só atraso 45 ms | 61,0% | 59,0% | 48,0% | 56,0% |
| Visão realista | 59,5% | 59,0% | 55,5% | 58,5% |
| Visão + robô realistas | 50,5% | 54,5% | 51,0% | 52,5% |

**Conclusão:** o histórico de 3 ações **não trouxe ganho claro** com visão realista (diferenças
dentro do ruído de ~±3,5 pontos com 200 episódios); só o caso ideal melhorou um pouco. O
atraso não parece ser compensável só com as últimas ações nesse formato. Também: o `best.pt`
é escolhido pela métrica de *treino* (ações amostradas, cenários sorteados) e nem sempre é o
melhor na avaliação; comparar sempre os dois checkpoints.
Ideias para depois: empilhar observações passadas (não só ações), rede recorrente (GRU),
prever o estado atual a partir do atrasado.

### Chute variável, velocidade variável e dinâmica variável
- `kick_mode="variable"`: a saída do chute escolhe 1–6,5 m/s. Conferido: pedindo 1,55 /
  3,75 / 6,5 m/s, a bola sai a 2,1 / 4,3 / 7,1 m/s (soma a velocidade do robô, ~0,5 m/s no
  teste). `kick_speed_noise` simula a imprecisão do chutador.
- `max_v_range` + `observe_max_v`: limite de velocidade sorteado e informado à rede (ex.:
  1,5 m/s no STOP, testes iniciais no robô real).
- `dynamics="randomized"`: novo `SimCore.set_team_specs` recria os robôs com outras
  especificações (`robot::Specs`) a cada episódio. Sorteia aceleração/frenagem (×0,5–1,3),
  giro (×0,6–1,3), massa (×0,8–1,4), dribbler (×0,8–1,1) e chutador (4–6,5 m/s). A rede não
  vê esses valores. Conferido: metade da aceleração → 0,50 s para chegar a 1,25 m/s (padrão
  0,18 s) e velocidade máxima 2,29 m/s (padrão 2,49).
- `kick_v4_var` (na fila, depois do v3): tudo junto, 4 M passos, a partir do `kick_v3_hist`.

### Bola em movimento / interceptação (`intercept_v1`) — em andamento
- `ball_speed_range`: bola começa rolando em direção aleatória; bola que sai do campo encerra
  o episódio como falha.
- Bola do simulador: desliza e freia rápido (3,0 → 2,2 m/s em 0,2 s), depois rola a
  ~0,35 m/s² (para em ~6,6 m a partir de 3 m/s).
- Com bolas de 0,5–3 m/s que param dentro do campo, o modelo antigo já pega 98,5% (92% com
  visão realista): fácil demais.
- Versão difícil (2–5 m/s, `ball_keep_inside=false`; com o robô parado a bola sai em 91%):
  modelo antigo só **13,5%** — corre para onde a bola está, não para onde vai estar.
- Treino: 0,5–4,5 m/s, pode sair, percepção variável + histórico, a partir do `smoke16`.
  *Resultado: pendente.*

### GPU
- Medido (rede 2×256, lote 8.192, 10 épocas × 16 minilotes): atualização PPO **1,6 s na CPU
  (2 threads) contra 0,7 s na GPU**; inferência por passo fica um pouco mais lenta na GPU
  (cópias), mas é pequena. Ganho principal: libera núcleos da CPU para o simulador.
- `ppo.py` passou a usar `--device auto` (GPU quando disponível). O simulador continua na CPU.
- Lição: dois treinos ao mesmo tempo na CPU, cada um com o torch usando 14 threads, derrubaram
  um deles para 64 passos/s; limitar `OMP_NUM_THREADS` resolveu.

### Teste no simulador "real" (simulator-cli pela rede)
- `ssl_marl/deploy/bridge.py`: SSL-Vision (UDP 127.0.0.1:10006) → tracker simples
  (diferença de posições + média móvel) → **o próprio `_observe` do ambiente** (uma cópia
  "sombra" recebe o estado rastreado, então a observação é idêntica à do treino) → política
  → `RobotControl` por UDP (10301) a 50 Hz. A cena inicial vem do `_reset_scene` do ambiente,
  enviada como teleportes (10300). Protobufs gerados sob demanda com `protoc`.
- Validação da ponte: teleporte e leitura batem (robô pedido (1,0; 2,0; 0,50) → visto
  (1,000; 2,002; 0,506)); andar para frente sai na direção do robô (0,501 rad para 0,5).
- Modelo `kick_v3_hist/model.pt`, 30 episódios por cenário (margem ~±9 pontos):

| Onde | Sucesso | Previsão no ambiente rápido |
|---|---|---|
| simulator-cli, `--realism None` | 63,3% | entre ideal (74%) e atraso 45 ms (56%) |
| simulator-cli, `--realism Realistic` | **60,0%** | visão realista: **58,5%** |

**Conclusão:** o modelo de percepção previu bem o desempenho no simulador completo pela rede
(60% medido × 58,5% previsto). Mesmo sem realismo, a cadeia pela rede tem algum atraso
(visão assíncrona, laço em tempo real), por isso fica abaixo do caso ideal.

### Interceptação (`intercept_v1`)
200 episódios por cenário (`model.pt`; `best.pt` deu praticamente igual):

| Cenário | modelo antigo (`smoke16`) | `intercept_v1` |
|---|---|---|
| Bola parada | 100% | 97,0% |
| Bola em movimento fácil (0,5–3 m/s, para no campo) | 98,5% | 95,0% |
| Difícil (2–5 m/s, pode sair), visão ideal | 13,5% | **22,0%** |
| Difícil, visão realista | 13,0% | **21,5%** |

**Conclusão:** ganho real na versão difícil (13 → 22%), com pequena perda nas fáceis. O treino
estabilizou em ~50% (faixa 0,5–4,5 m/s). Falta saber o teto: muitas bolas rápidas saem do
campo antes de qualquer robô alcançar. Próximo: medir o teto (quantos episódios são
alcançáveis em teoria) e/ou sortear bolas que passam perto do robô.

### Ainda não é multiagente
Todos os treinos até aqui usam **um robô** (`n_blue=1`, sem adversário). A infraestrutura já é
multiagente (PettingZoo, um agente por robô, observação dos outros robôs, referencial por
time, PPO com parâmetros compartilhados; testado com 2 azuis e com 2×2), mas falta: tarefa com
motivo para cooperar, adversário (scriptado → self-play) e crítico centralizado (MAPPO).
Ordem planejada: goleiro scriptado → 2 atacantes × goleiro → passe → 2×2 self-play.

### Repositório
Publicado em https://github.com/Thxssio/SSL-MARL (público). Builds, `runs/` e `logs/` ficam
fora do git; as dependências do simulador (Bullet, Eigen, protobuf, 29 MB) entram porque o
CMake usa os arquivos locais.

### Próximos passos
1. Resultados de v3 (histórico) e v4 (tudo variável); interceptação.
2. Ponte para o simulador real: SSL-Vision/tracker do TAURA → mesma observação → política
   (ONNX) → comandos UDP a 50 Hz. Medir a queda em cada etapa (sim ideal → sim com visão →
   cadeia completa → robô real devagar → robô real).
3. Medir o robô real (aceleração, velocidade máxima, chute × comando, atraso total) e criar
   um perfil de dinâmica com esses valores.
4. Goleiro, depois 2×2 (as entradas "+4 por robô" passam a importar); avaliar abordagem
   hierárquica (comportamentos) como no trabalho de mestrado.
