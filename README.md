# TCC — Aprendizado por reforço multiagente na RoboCup SSL

Ambientes de RL (PettingZoo) para a RoboCup Small Size League, Divisão B, rodando
diretamente sobre o simulador da ER-Force, sem rede e sem ROS.

| Pasta | Conteúdo |
|---|---|
| [`simulator/`](simulator/) | Simulador da ER-Force (Robotics Erlangen e.V., GPLv3) com o binding Python `erforce_sim` (`src/python/`) e pequenas adições no núcleo (`currentState`, `setVisionEnabled`) |
| [`ssl_marl/`](ssl_marl/) | Pacote Python: ambientes, percepção, dinâmica, treino PPO, avaliação e viewer — ver [ssl_marl/README.md](ssl_marl/README.md) |
| [`ssl_marl/docs/DIARIO.md`](ssl_marl/docs/DIARIO.md) | Diário de pesquisa: experimentos, resultados e decisões |

## Começo rápido

```bash
cmake -S simulator -B simulator/build-py -DBUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build simulator/build-py --target erforce_sim -j6
cd ssl_marl
pip install numpy gymnasium pettingzoo torch tensorboard pillow pygame PyQt6 pytest
python3 -m pytest -q tests
python3 -m ssl_marl.training.ppo --task go_to_ball --total-steps 1000000 --run-name gtb
```

## Licença

O código em `simulator/` é da ER-Force e está sob a GNU GPL v3 (ver cabeçalhos dos
arquivos). Trabalhos derivados distribuídos junto com ele precisam ser compatíveis com a GPLv3.
