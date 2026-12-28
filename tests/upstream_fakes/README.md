Stand-ins for the PyTorch packages that the MOSS-TTS and OmniVoice workers import.

Only the calls the workers make exist here. Names, arguments, output shapes and rejected
arguments follow the upstream sources listed in `docs/MODELS.md`. No upstream code is copied and
no speech is produced. Put this directory on `sys.path` (or `PYTHONPATH` for a subprocess) to
use it. Do not install it next to the real packages.
