# Prompt: simulador da ER-Force rápido em Python (para RL)

Cole o bloco abaixo no Claude Code / Codex, dentro do repositório que tem o simulador da
ER-Force (a árvore com `src/amun/simulator`, `src/core`, `src/protobuf`, `config/` e o
`CMakeLists.txt` que baixa Bullet e protobuf).

---

```text
Quero usar o simulador da ER-Force (RoboCup SSL) para aprendizado por reforço, chamando o
núcleo da física direto do Python, sem simulator-cli, sem UDP/multicast e sem esperar o
relógio de parede. O objetivo é um módulo Python `erforce_sim` (pybind11) com uma classe
`SimCore` que avança a simulação de forma síncrona e devolve o estado em arrays numpy.
Antes de codar, leia src/amun/simulator/simulator.{h,cpp}, simrobot.cpp, simball.cpp,
src/core/timer.h, src/core/coordinates.h, src/protobuf/robot.cpp (robotSetDefault),
src/simulator/simulator.cpp (o main do simulator-cli) e os cmake/Build*.cmake.

## 1. Mudanças mínimas no Simulator (src/amun/simulator)
- Adicione em Simulator (público):
  - `world::SimulatorState currentState() const` → monta o estado verdadeiro: tempo, bola
    (`m_data->ball->writeBallState`) e cada robô azul/amarelo (`robot->update(..., ball)`).
  - `void setVisionEnabled(bool)` + membro `m_visionEnabled` (padrão true). Em `process()`,
    só gere/envie pacotes de visão se `m_visionEnabled`; isso economiza muito tempo no treino.
- `process()` já é público (slot); é ele que avança um tick.

## 2. Build
- `option(BUILD_PYTHON_BINDINGS ... OFF)` no CMakeLists raiz; quando ON:
  `set(CMAKE_POSITION_INDEPENDENT_CODE ON)` ANTES dos ExternalProject, e repasse
  `-DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=${CMAKE_POSITION_INDEPENDENT_CODE}` nos
  CMAKE_ARGS de Bullet e protobuf (bibliotecas estáticas dentro de um .so precisam de PIC).
- `src/python/CMakeLists.txt`: find_package(Python3 Interpreter Development.Module),
  pybind11 via `python -m pybind11 --cmakedir`, `pybind11_add_module(erforce_sim ...)`,
  link com o alvo do simulador, core, protobuf e QtCore (a versão que o projeto usa),
  saída em `${CMAKE_BINARY_DIR}/python`. Use um diretório de build separado
  (ex.: build-py) com -DCMAKE_BUILD_TYPE=Release.

## 3. SimCore (src/python/erforce_sim.cpp)
- Construtor(geometry="2023B", realism="None", n_blue, n_yellow, seed, vision=false):
  - `std::setlocale(LC_NUMERIC, "C")` PRIMEIRO (em locale pt_BR a leitura dos configs em
    texto do protobuf quebra com vírgula decimal).
  - `loadConfiguration("simulator/<geometry>", &setup)` e o realism em
    `cmd->mutable_simulator()->mutable_realism_config()`.
  - Um `Timer` próprio (core/timer.h) com `setTime(t0, 0.0)`; `Simulator(&timer, setup, true)`;
    `setVisionEnabled(vision)`.
  - Times: `robotSetDefault(&specs)` e `set_team_blue/yellow` com ids 0..n-1;
    `simulator.enable=true`, `transceiver.charge=true`; `handleCommand`.
  - Conecte `sendRadioResponses` (lambda) para guardar por robô `ball_detected` (IR) e
    `cap_charged`. Conexão direta funciona sem event loop.
- `set_commands(is_blue, array (N,6))`: [forward, left, angular, kick_speed, kick_angle,
  dribbler] → `sslsim::RobotControl` com `move_command.local_velocity` (mesma mensagem do
  rádio real); guarde como pendente.
- `step(dt)`: entregue os pendentes com `handleRadioCommands(control, is_blue, now - 1)`
  (processingStart no passado → aplicado no próximo tick) e depois avance em sub-passos de
  5 ms: `t += 5ms; timer.setTime(t, 0); sim->process();` até chegar em now+dt.
  Use `py::call_guard<py::gil_scoped_release>()` no step.
- `robots(is_blue)` → (N,10) float32 [id, x, y, theta, vx, vy, omega, touches_ball, IR,
  cap_charged]; `ball()` → (6,) [x, y, z, vx, vy, vz]. CONVERTA do frame interno do
  simulador para o frame da visão SSL em metros: x_vision = p_y, y_vision = -p_x (o mesmo
  para velocidades); orientação a partir do quaternion (yaw) já no frame da visão.
  Confira com src/core/coordinates.h e valide com um teste (robô andando para +x).
- Teleportes via `ssl_control.teleport_robot / teleport_ball` (unidades da mensagem SSL:
  mm e mm/s → multiplique por 1000). São aplicados no próximo tick.
- `field()` → dict (comprimento, largura, gol, área, raios) a partir do setup.
- (Opcional) `set_team_specs(is_blue, dict)`: recria os robôs de um time com
  robotSetDefault + overrides (massa, acelerações *strategy* a_speedup/a_brake f/s/phi,
  shot_linear_max, dribbler_width) via set_team; serve para randomizar a dinâmica.
- Antes do PYBIND11_MODULE: `#undef slots` (macro do Qt conflita com o pybind11).

## 4. Lado Python
- Loader que acha o .so em build-py/python (ou $ERFORCE_SIM_PATH).
- Ambiente PettingZoo ParallelEnv: controle a 50 Hz (step(0.02)), ação
  [frente, lado, giro, chute] em [-1,1] escalada para m/s e rad/s, observação egocêntrica.
- Paralelismo: vários ambientes por processo, processos criados com `fork` a partir de um
  módulo que NÃO importa torch (com spawn/forkserver cada processo carrega o PyTorch e
  gasta ~300 MB). Rode avaliações em paralelo com OMP_NUM_THREADS=1; use a GPU para o PPO.
- Se for usar PyQt6 junto (viewer), importe o PyQt6 ANTES do erforce_sim (o simulador
  carrega o Qt do sistema e o PyQt6 traz outra versão).

## 5. Validação (faça antes de treinar)
1. Robô parado no centro, comando forward=1 m/s → x aumenta ~1 m/s após a aceleração.
2. Bola a 0,3 m na frente, robô avança devagar com kick_speed=5 → bola sai ~5 m/s + v do robô.
3. Teleporte de robô e bola cai na posição pedida (frame da visão, metros).
4. Mesma semente + mesmas ações → mesma trajetória (determinismo).
5. Velocidade: um SimCore com 1 robô deve passar de ~4.000 passos de 20 ms por segundo
   em um núcleo; meça com e sem visão.
Escreva testes pytest para 1–4.
```

---

Resultado esperado: ~4.000–5.000 passos/s por ambiente (~80–100× o tempo real) e, com
64 ambientes em 8 processos, 2.400–3.600 passos/s de treino num notebook de 14 núcleos.
