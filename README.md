# agent-CLI

A terminal agent that runs any GGUF model directly on your machine. The CLI connects to nothing outside it: there is no account, no API key and no remote model.

![A session: the model reads a file, asks before it edits it and before it runs the tests, and reports the result](docs/demo.gif)

*Recorded at real speed, with the [recommended model](#recommended-model) on an Apple M4 with 16 GB.*

**Status:** early development, and already usable. What works today:

- Chat with a local model, with the reply shown as it is written.
- Reading, writing and editing files, and running commands. Anything that changes something asks you first.
- The model's thinking shown apart from the answer, turned on or off with `/think`.
- A history of every conversation, continued with `agentcli -r`.
- Recall of the closest earlier turns of the folder, with an embedding model (optional).

## The idea

- **Local only.** The CLI starts `llama-server`, the server program of llama.cpp, with the model file on your machine, and stops it when the session ends. The server answers only on this machine, and it is the only thing the CLI connects to.
- **Any GGUF model.** The project was born to run ADA, the author's own model, but nothing in the code knows which model is running. Whatever changes from one model to another comes from outside, through an environment variable.
- **An agent, not just a chat.** The model can ask for a tool (read a file, run a command), and the CLI is the one that executes it.
- **Earlier conversations recalled, when you want it.** With an embedding model configured, each message is searched among the earlier turns of the folder, and the closest ones go to the model with it. The search runs on this machine as well.
- **Your own system prompt.** A variable points to a text file with the system prompt, so you change how the agent behaves without touching the code.

## Installation

It runs on macOS and is written for Linux too, but it has only been tested on a Mac with Apple Silicon. It does not build on Windows.

You need:

- **Memory for the model.** The model is held whole in memory, and its context needs more. The [recommended one](#recommended-model), a file of 5.8 GB, was tested on a Mac with 16 GB; with less, choose a smaller model.
- **[Rust](https://rustup.rs)**, tested with 1.100.
- **A C and C++ compiler.** On macOS, `xcode-select --install`.
- **CMake**, to build `llama-server`. On macOS with [Homebrew](https://brew.sh), `brew install cmake`; on Debian or Ubuntu, `sudo apt install cmake`.

### 1. llama-server

The CLI passes options to `llama-server` that change between versions of llama.cpp, and it is tested with commit `709fe75`. Build that version from the sources:

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 709fe75
cmake -B build -DBUILD_SHARED_LIBS=OFF -DLLAMA_OPENSSL=OFF
cmake --build build --config Release --target llama-server
sudo cp build/bin/llama-server /usr/local/bin/
cd ..
```

Metal is on by default on a Mac; for an NVIDIA GPU add `-DGGML_CUDA=ON` to the first `cmake`. `-DBUILD_SHARED_LIBS=OFF` makes a single file that can be copied anywhere on the PATH. `/usr/local/bin` is already on the PATH on macOS and Linux and is the usual folder for programs built by hand.

### 2. The CLI

```bash
git clone https://github.com/VictorAraujopy/agent-CLI && cd agent-CLI
cargo install --path . --locked
```

This copies the program, `agentcli`, to `~/.cargo/bin`, so it can be called from any folder. Wherever you call it from, it reads the `.env` of the folder you cloned: the path of that folder is written in the program when it is built, so install it again after moving the folder.

### 3. A model

Any GGUF model made to follow instructions works; one trained to use tools works better. To start with the recommended one (a download of 5.8 GB), from the folder you cloned:

```bash
mkdir -p storage/models
curl -L -o storage/models/Ornith-1.5-9B-Q4_K_M.gguf \
  https://huggingface.co/ornith-ai/Ornith-1.5-9B-GGUF/resolve/main/Ornith-1.5-9B-Q4_K_M.gguf
```

The `storage/` folder stays out of git.

### 4. The settings

```bash
cp .env.example .env
```

In the `.env`, give the path of the model:

```bash
AGENT_CLI_MODEL_PATH=storage/models/Ornith-1.5-9B-Q4_K_M.gguf
```

It is the only variable required. Now go to the folder you want to work in and call `agentcli`.

## Recommended model

[Ornith 1.5 9B](https://huggingface.co/ornith-ai/Ornith-1.5-9B-GGUF), in the file `Ornith-1.5-9B-Q4_K_M.gguf` (5.8 GB, MIT license), is the model the author uses. It is trained for code, and it is a recommendation only: nothing in the CLI depends on it.

Measured on an Apple M4 with 16 GB:

- It loads with 112,384 tokens of context.
- It writes about 13 to 16 tokens per second.
- On ten hard programming tasks in each language, each tried twice with up to 12 minutes a try, its code was right in 16 of 20 tries in Python and 11 of 20 in Rust.

## Configuration

Everything is set through environment variables, in a `.env` file that stays out of git. Copy `.env.example` to `.env` and fill in the values.

| Variable | Value | Required |
|---|---|---|
| `AGENT_CLI_MODEL_PATH` | Path to the `.gguf` file of the model. A relative path starts at the project folder. | Yes |
| `AGENT_CLI_SYSTEM_PROMPT_PATH` | Path to a text file with the system prompt. A relative path starts at the project folder. When empty, the project's [default prompt](src/agent/default_system_prompt.md) is used. A file with no text is an error. | No |
| `AGENT_CLI_EMBEDDING_MODEL_PATH` | Path to the `.gguf` file of an embedding model. It turns on the recall of earlier turns. A relative path starts at the project folder. When empty, nothing is searched. | No |

The default prompt tells the model to do what is clear without asking, to ask you instead of guessing when something is missing, to stop when the same thing fails twice, and to take recalled turns as suggestions and not as the request. To write your own, copy it to a file outside git, such as `storage/system_prompt.md`, and give its path.

The recall was tested with EmbeddingGemma, `embeddinggemma-300M-Q8_0.gguf` (334 MB), from [ggml-org/embeddinggemma-300M-GGUF](https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF).

A variable set in your shell wins over the `.env`, so another model can be tried for one session without editing the file:

```bash
AGENT_CLI_MODEL_PATH=~/models/another.gguf agentcli
```

## Running

```bash
agentcli
```

`agentcli -r` (or `--resume`) first lists the earlier conversations of the folder you call it in, to continue one.

`agentcli --run-task "<prompt>"` runs one prompt with no screen, saves the conversation and exits. It is what the model puts in your crontab when you ask it to schedule a task, and it waits up to 6 hours for the memory the model needs. The task runs from your home folder, so `agentcli -r` called there lists it. To cancel one, delete its line with `crontab -e`.

The screen opens at once and the model loads; the message box unlocks when it is ready. The banner then shows the model and the context it got, in tokens.

| Key | What it does |
|---|---|
| `enter` | Sends the message. |
| `esc` | Stops the turn: the reply being written, the command running, or the question about a tool, which counts as refused. What was written and done stays in the conversation. |
| `y` / `n` | Allows or refuses the tool the screen asks about. |
| `ctrl+q` | Quits. During the load of the model, the session closes as soon as the load ends; during a turn, it stops the turn and closes once the turn is saved, and a second `ctrl+q` closes at once. In the list of `-r` it closes at once too. |
| `ctrl+c` | Copies the text selected with the mouse, in the conversation or in the message box. |

A message that starts with a slash, with the command right after it, is a command: the session runs it and the model never receives it. While you type one the message box changes color and suggests the rest (`→` accepts). A slash followed by a space, or anywhere else in the message, is ordinary text.

| Command | What it does |
|---|---|
| `/think` | Tells whether the model is told to think. |
| `/think on`, `/think off` | Turns the thinking on or off, until the session ends. |
| `/reload` | Loads the model again, for when it broke. The conversation continues. |

What the model thinks before it answers is shown above the reply, in a muted color. A click on a link opens it in the browser. Each tool a reply asks for is shown under it: its name, what it acts on, the lines it would add (`+`) or remove (`-`), and, once it ran, a short summary of its result. The status line shows how much of the model's context the conversation takes, as a share and in tokens. With the recall on, a muted line under your message says how many earlier turns the model reads with it, or a line in the warning color says why the search failed.

## How it works

```
environment variables ──► llama-server loads the .gguf ──► session opens

inside the session, for each message:

  you type
      │
      ▼
  the closest earlier turns of the folder join your message
  (only when an embedding model is configured)
      │
      ▼
  the conversation is formatted the way the model expects
      │
      ▼
  the model generates the response, piece by piece
      │
      ├── text ──────────► shown on screen
      │
      └── tool request ──► the CLI runs it and hands the result back
                           to the model, which generates again

  everything said goes into the history, saved in the database
```

Each model has a `llama-server` of its own, started and stopped by the session:

```
session ──┬──► llama-server, on the GPU ─────────► the model of the conversation: writes the replies
          └──► llama-server, on the processor ───► the embedding model: turns texts into vectors
               (only when one is configured)
```

The parts, by the role each one plays:

| Part | What it does |
|---|---|
| Session (`src/main.rs`) | The program itself, to be read first: opens the screen, loads the model, waits for each message, asks the model for a reply and runs the tools it asks for, until you quit. Each step is a call to one of the parts below. |
| Configuration | Reads the environment variables. It is the only place that reads them. |
| Loading | Starts a `llama-server` with a `.gguf` file, for the conversation or for the embeddings, and stops it. |
| Generation | The model of the conversation: sends the messages to its `llama-server` and returns the response piece by piece. It never prints anything. |
| Conversation | Keeps the messages, which start with the system prompt, and the turn being made: what was recalled for it, the replies and the results of the tools. It drops the oldest turns when the context fills, and gives each turn to the history when it ends. |
| Turn | The steps of a turn, one function each: the search of earlier turns, a reply of the model, and the tools it asks for, once you allow them. |
| Tools | Reading, writing and editing a file, and running a command. Checks the arguments the model wrote, runs the call and returns the result, or the reason it failed, for the model to read. The same tools for every model. |
| History | Saves each turn as it ends, in a SQLite file in your home folder, and reads back the conversations of a folder for `agentcli -r`. It also keeps the vectors of the recall. |
| Recall | Only with an embedding model. Turns each message and each earlier turn of the folder into a vector, and hands the conversation the turns closest in meaning to the message. |
| Commands | Session commands, which start with `/`: `/think` and `/reload`. |
| Screen | The terminal: hands the session what you type and shows what the session tells it. |

## Design decisions

The reason for each choice, with the measurements behind the numbers, is in [docs/design.md](docs/design.md). The ones that matter most when you use it:

- **Local only.** An agent reads a lot that is private, so the program has no way to open an HTTPS connection at all.
- **Changes wait for you.** Writing or editing a file, or running a command that does more than read, needs your `y`.
- **A session you stay in.** The model is loaded into memory when the CLI opens and leaves it when the CLI closes, so every open terminal loads the model again.
- **The context is sized for your machine.** The CLI gives the model the largest context that fits in the memory of the GPU.

## Security

- The CLI connects only to the servers it starts, on `127.0.0.1`: it is the only address in the program, which is compiled without TLS. The requests ignore any proxy set in the environment and follow no redirect, so what is sent to a model never leaves the machine.
- Two things can still reach the network, and only when you say so: a command the model asks for, such as `curl` or `git push`, which runs after your `y`, and a link of a reply, which your browser opens when you click it.
- Each server answers only on `127.0.0.1`, and only to requests with the key the session makes for it when it starts. The key reaches the server through its environment, which other users of the machine cannot read, and not through its command line, which they can; nothing else of the session's environment reaches it.
- The logs of the servers, and the files that tell which session started each one, live in a folder of the temporary folder that only your user can open (`agent-cli-<your user id>`). On Linux, where every user shares the temporary folder, the CLI refuses a folder another user made or can write to.
- The `.env` file stays out of git: the paths in it say where your files are.
- A system prompt with personal content belongs in a file that stays out of git.
- The history, `~/.agent-cli/history.db`, holds every conversation, with what the tools read and what the commands wrote, and the excerpts and vectors of the recall. The file and its folder are created readable only by your user.
- No connection to the history can load an extension of SQLite. The functions of `sqlite-vec` are compiled into the program, and only the connection of the search has them.
- A link in a reply opens only when you click it, and only if it is a web address (`http` or `https`), so a reply cannot make a file or another program open.
- The model only asks; the CLI is the one that executes. Writing or editing a file always waits for `y`, and so does reading a secret (`.ssh`, `.gnupg`, `.aws`, the history, `.env` and `.netrc` files). A command waits too, unless the CLI can tell it only reads and reaches no secret. Any other file, anywhere on the machine, is read with no question and goes to the model.
- A scheduled task asks nothing: no one is there to answer, so every tool runs, except the one that schedules tasks. Your `y` when it is scheduled covers all it does later. Do not schedule one that reads what other people write, such as emails: the text can tell the model to run a command.
- A command runs with no input and with no terminal, so it never draws over the screen, and `esc` ends it together with everything it started.
- What a tool returns can steer the model. The chat marks of the model's format written in a file (such as `<|im_start|>`) reach the model as real marks, so a file can pose as a message of the user. Asking before every change is what keeps such a file from acting through the model: read what a call does before you answer `y`.

## License

Copyright 2026-2027 [VictorAraujopy](https://github.com/VictorAraujopy), under the [PolyForm Shield License 1.0.0](LICENSE.md). In short, and with the license itself being what counts:

- You can use the CLI for anything, at work included, and change it.
- You can share it, changed or not, as long as the license and the copyright notice go with it.
- You cannot use it to make a product that competes with it, not even a free one.

The code can be read by anyone, but this is not an open source license, because of that last rule. The models are not part of the project: each has a license of its own.
