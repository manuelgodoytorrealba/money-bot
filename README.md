# Money Bot

Bot modular para observación y paper trading de Polymarket con núcleo decisor determinista, SQLite, Telegram y loop continuo para servidor local.

## Estado actual

Lo que queda operativo hoy:

- fetch live de Polymarket con Gamma + midpoint CLOB
- `inspect` manual por terminal
- `run` continuo 24/7 en `paper` usando Polymarket real
- persistencia completa en SQLite
- alertas y comandos básicos por Telegram
- mark-to-market paper
- refresh de métricas aprendidas desde la DB

Lo que todavía no existe:

- ejecución real de órdenes
- settlement/resolución automática real de mercados
- edge validado con histórico resuelto de Polymarket

## Comandos principales

Arrancar el runtime continuo en paper:

```bash
python3 main.py run
```

Ejecutar un solo ciclo y ver la salida completa:

```bash
python3 main.py run --once
```

Ejecutar un ciclo con sample local:

```bash
python3 main.py run --once --snapshot-file data/sample_polymarket_markets.json --limit 10
```

Inspección manual:

```bash
python3 main.py inspect --provider polymarket --limit 10
```

Estado operativo:

```bash
python3 main.py status
```

Refrescar métricas aprendidas desde la DB:

```bash
python3 main.py refresh-metrics
```

Un ciclo de paper review sin loop:

```bash
python3 main.py polymarket-paper --limit 10
```

## Comandos rápidos

Si usas `zsh` en macOS, puedes cargar comandos cortos para operar sin recordar rutas largas.

Instalación:

```bash
echo 'source /Users/brain/Desarrollos/money-bot/scripts/moneybot.zsh' >> ~/.zshrc
source ~/.zshrc
```

Comandos disponibles:

- `moneybot`
- `bot-inspect`
- `bot-run`
- `bot-status`
- `bot-debug`
- `bot-tail`
- `bot-loop`

Guía corta:

- [OPERAR.md](/Users/brain/Desarrollos/money-bot/OPERAR.md)

## Configuración

1. Crear entorno:

```bash
cp .env.example .env
cp config/settings.example.yaml config/settings.yaml
```

2. Editar `.env`:

```bash
APP_MODE=paper
APP_ENV=dev
APP_DB_PATH=data/bot.db
APP_POLYMARKET_PAPER_DB_PATH=data/polymarket_paper.db
APP_BACKTEST_DB_PATH=data/backtests.db
APP_CONFIG_PATH=config/settings.yaml
APP_LOG_LEVEL=INFO
APP_LOG_DIR=logs
APP_MAX_CYCLES=0
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=
```

3. Ajustar `config/settings.yaml`.

Parámetros más importantes:

- `runtime.loop_interval_seconds`
- `runtime.provider_max_retries`
- `runtime.alert_dedupe_seconds`
- `polymarket.fetch_limit`
- `polymarket.min_liquidity`
- `polymarket.min_volume`
- `polymarket.min_price`
- `polymarket.max_price`
- `polymarket.max_spread`
- `polymarket.min_hours_to_resolution`
- `polymarket.max_hours_to_resolution`
- `polymarket.allowed_categories`
- `polymarket.blocked_categories`
- `polymarket.blocked_question_keywords`

## Telegram

El runtime envía:

- `bot_started`
- `bot_stopped`
- `provider_error`
- `safe_mode`
- `cycle_summary`
- `heartbeat`
- señales con `edge/EV/trust/size/decision`
- sugerencias de recalibración

Comandos soportados:

- `/status`
- `/pause`
- `/resume`
- `/mode`
- `/positions`
- `/risk`
- `/pnl`
- `/recalibration`
- `/last_signals`
- `/kill_switch`

## Persistencia

DB operativa Polymarket paper:

- `market_snapshots`
- `signals`
- `decisions`
- `orders`
- `positions`
- `paper_market_state`
- `paper_position_marks`
- `runtime_cycles`
- `alert_history`
- `market_memory`
- `learned_metrics`
- `system_events`
- `error_events`

Esto permite:

- evitar spam de alertas repetidas
- tener memoria de mercados vistos
- ver el último ciclo y estado
- refrescar métricas simples desde datos acumulados

## Despliegue local en Ubuntu

Instalación mínima:

```bash
sudo apt update
sudo apt install -y python3 python3-pip
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
cp config/settings.example.yaml config/settings.yaml
python3 main.py run --once
```

Si el ciclo único sale bien:

```bash
python3 main.py run
```

## systemd

Hay un ejemplo en:

- [`deploy/money-bot.service`](/home/manuel/Desarrollos/money-bot/deploy/money-bot.service)

Uso sugerido:

```bash
sudo cp deploy/money-bot.service /etc/systemd/system/money-bot.service
sudo systemctl daemon-reload
sudo systemctl enable money-bot
sudo systemctl start money-bot
sudo systemctl status money-bot
journalctl -u money-bot -f
```

## Validación

```bash
python3 -m compileall src tests main.py
python3 -m unittest discover -s tests -p 'test_*.py'
python3 main.py run --once
python3 main.py status
python3 main.py refresh-metrics
```

## Limitaciones actuales

- no hay live trading real
- no hay resolución automática completa de mercados
- el trust live sigue limitado por falta de outcomes resueltos
- el modelo sigue siendo heurístico y no tiene edge validado

El objetivo de esta versión es correr estable 24/7 en paper, observar, registrar y aprender con datos reales de Polymarket.
