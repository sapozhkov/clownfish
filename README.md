# Clownfish

## Quick start

Python 3.9+ and an ANSI terminal are required. Press `Ctrl+C` to quit.

```sh
git clone https://github.com/sapozhkov/clownfish.git
cd clownfish
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python clownfish.py --random
```

## Commands

Run these from the repository directory.

| Command | Result |
| --- | --- |
| `.venv/bin/python clownfish.py` | Play the original color aquarium. |
| `.venv/bin/python clownfish.py --random` | Generate a new route and reef. |
| `.venv/bin/python clownfish.py --seed 45 --reef-seed 8` | Replay a specific route and reef. |
| `.venv/bin/python clownfish.py --mono 2` | Use a monochrome style. Choose a number from 1 to 10. |
| `.venv/bin/python clownfish.py --mono 2 --random` | Combine monochrome and random behavior. |
| `.venv/bin/python clownfish.py --random --dur 20` | Play for 20 seconds, then exit. |
| `.venv/bin/python clownfish.py --help` | List all options. |
