# Comandos rápidos

Estos comandos están pensados para operar el bot sin recordar rutas largas.

## Qué hace cada comando

- `moneybot`
  - te lleva al repo del proyecto.

- `bot-inspect`
  - lanza un escaneo rápido de oportunidades:
  - `./.venv/bin/python main.py latency-inspect --limit 50 --top 5`

- `bot-run`
  - corre el paper HFT durante 5 minutos con debug de discovery:
  - `./.venv/bin/python main.py latency-hft-paper --duration-seconds 300 --warmup-seconds 0.5 --debug-discovery`

- `bot-status`
  - muestra las métricas actuales de latency:
  - `./.venv/bin/python main.py latency-status`

- `bot-debug`
  - corre una versión corta de debug durante 10 segundos:
  - `./.venv/bin/python main.py latency-hft-paper --duration-seconds 10 --warmup-seconds 0.5 --debug-discovery`

- `bot-tail`
  - sigue el log recomendado:
  - `logs/app.log`

- `bot-loop`
  - ejecuta en orden:
  - `bot-inspect`
  - `bot-run`
  - `bot-status`

## Instalación en macOS / zsh

Añade esto a tu `~/.zshrc`:

```zsh
source /Users/brain/Desarrollos/money-bot/scripts/moneybot.zsh
```

Luego recarga la shell:

```bash
source ~/.zshrc
```

## Uso diario

Flujo simple:

```bash
moneybot
bot-inspect
bot-run
bot-status
```

Si solo quieres una prueba corta:

```bash
bot-debug
```
