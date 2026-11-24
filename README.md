# PSOneLLM

## Requirements

- [PSn00bSDK](https://github.com/Lameguy64/PSn00bSDK), installed at `~/psn00bsdk`
- CMake 3.21 or newer
- Ninja

## Building

```bash
cd PSOneLLM
make
```

| Command        | What it does                                |
|----------------|---------------------------------------------|
| `make`         | Configures on first run, then builds        |
| `make clean`   | Deletes `build/` and `image/`               |
| `make rebuild` | `clean` + `make`                            |

If the SDK is installed somewhere else:

```bash
make PSN00BSDK_PREFIX=/path/to/psn00bsdk
```

Output:

- `PSOneLLM/image/psonellm.bin` / `psonellm.cue`: CD image
- `PSOneLLM/build/psonellm.exe`: PS-EXE, can be loaded directly in an emulator

## Running

Open `PSOneLLM/image/psonellm.cue` (or `PSOneLLM/build/psonellm.exe`) in an emulator such as DuckStation.

## Adding code

- Source files: put `.c` (or `.s`) files anywhere under `src/`. They are picked up automatically on the next `make`.
- Headers: put `.h` files under `include/` and include them relative to it, e.g. `#include "primitives/vector.h"`.
- Headers are not compiled on their own. They are compiled as part of each `.c` file that includes them.
