# agent-CLI

A terminal agent that runs any GGUF model directly on your machine. The CLI connects to nothing outside it: there is no account, no API key and no remote model.

> **Status:** early development. A session works: the screen opens at once, the model loads, and its reply appears on the screen piece by piece. The model reads, writes and edits files and runs commands, and asks you first for anything that changes something. `/think` turns its thinking on or off, and `/reload` loads it again when it broke. Every turn is saved in a history, and `agentcli -r` continues an earlier conversation of the folder. With an embedding model configured, which runs on your machine too, each message also brings to the model the closest earlier turns of the folder.

## The idea

- **Local only.** The CLI starts `llama-server`, the server program of llama.cpp, with the model file on your machine, and stops it when the session ends. The server answers only on this machine, and it is the only thing the CLI connects to.
- **Any GGUF model.** The project was born to run ADA, the author's own model, but nothing in the code knows which model is running. Whatever changes from one model to another comes from outside, through an environment variable.
- **An agent, not just a chat.** The model can ask for a tool (read a file, run a command), and the CLI is the one that executes it.
- **Earlier conversations recalled, when you want it.** With an embedding model configured, each message is searched among the earlier turns of the folder, and the closest ones go to the model with it. The search runs on this machine as well.
- **Your own system prompt.** A variable points to a text file with the system prompt, so you change how the agent behaves without touching the code.

## Installation

Requires [Rust](https://rustup.rs) (tested with 1.100), CMake, and a C and C++ compiler (on macOS, `xcode-select --install`).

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

Any GGUF model made to follow instructions works; one trained to use tools works better. To start with the [recommended one](#recommended-model), from the folder you cloned:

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

On a machine with less memory, choose a smaller model.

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

| Decision | Why |
|---|---|
| Local only | An agent reads a lot that is private: code, notes, whatever a command prints. With no remote model there is no key to keep, nothing to pay for each use and no network needed. It is not a setting that can be changed by mistake: the only address in the program is `127.0.0.1`, and it is compiled without TLS, so it cannot open an HTTPS connection at all. |
| Models served by `llama-server` | One command and it runs: the CLI starts the server with the model and stops it when the session ends. Every model then speaks the same format, chat completions. llama.cpp writes the conversation with the chat template stored in the `.gguf`, and turns what the model writes into tool requests in whatever layout that model was trained with; without it the CLI would need its own reader for each family of models. |
| GGUF models only | It is the format in which practically every open model is distributed. A single loader covers all of them. |
| Rust on top of llama.cpp | Generation runs in C++ inside llama.cpp, so the language of the CLI does not make a model faster. Rust gives a single program with nothing to install beside it, which opens in under 0.1 seconds and takes about 10 MB of the memory the model needs, and a compiler that refuses a thread using what another one is changing. |
| The session runs in `main`, and the screen in a thread of its own | Whoever reads `main`, or puts a breakpoint in it, follows the whole session from top to bottom: nothing of it is hidden behind a callback or in another thread. The screen has to answer the keys and be drawn while the model writes, so it is the one that runs apart, with a second thread that reads the keyboard. Only the screen draws: `main` and the keyboard tell it what happened through one channel, and it takes one thing at a time from it. |
| The screen is built on cells, with `ratatui` | `ratatui` compares each drawing with the last one and sends the terminal only the cells that changed. What is above the cells is written here: splitting text into rows, Markdown, tables, scrolling, selecting text, the message box and the list. The rows of a reply are kept and made again only when its text or the width changes, so a long conversation does not slow the next reply. |
| No code written for one model | Code written for one specific model carries that model's quirks (conversation format, tool format). Here nothing may depend on which model it is: the chat template stored in the `.gguf` formats the conversation, and llama.cpp reads the model's tool requests. |
| The model gets the largest context the machine holds, never above the one it was trained with | The context is not a setting: nobody should need to know that number to use a model. llama.cpp reserves the memory of the whole context when a model loads, and recent models are trained with contexts that take more memory than most machines have. So the CLI starts `llama-server` with `--fit`: llama.cpp works out the largest context that fits in what the GPU has free, leaving 3 GiB free, never above the trained context and never below 4096 tokens. The GPU needs part of that room to read a message: with 512 MiB, a 9B model (Q4_K_M) on a Mac with 16 GB loaded with 183,552 tokens of context and ran out of memory at the first message; with 3 GiB it gets 112,384 and replies. On a Mac llama.cpp only counts what its own process takes of the GPU, so another program that fills it, such as a second session, is not seen and the memory can run out at the first reply (see the next rows). When not even 4096 tokens fit, llama.cpp only writes a warning in its log and loads the model with 4096; a model the memory cannot hold then fails to load with llama.cpp's own error. |
| A model that can think is told to think | The chat template of some models has a switch, `enable_thinking`, that lets the model write its thinking before the answer; every request asks `llama-server` to give that switch to the template, on until `/think off`. A template with no such switch ignores it. `llama-server` hands the thinking apart from the answer, and the CLI puts it at the start of the reply, between `<think>` and `</think>`, the marks models of several families use; they are the only format fixed in the code, and the screen uses them to show the thinking apart from the answer. A small model may never end its thinking: `esc` stops it, and `/think off` turns its thinking off. The thinking of earlier replies is never given back to the model: only the answers are. |
| Flash attention is always on | Without it llama.cpp keeps a table of attention scores that grows with the context, and a long context takes far more memory. |
| A model that broke is loaded again with `/reload` | `llama-server` can end in the middle of a session, and when the memory of the GPU runs out on a Mac it goes on running but fails every reply until it is started again. The session stays open: the reply that failed says which of the two happened, and your message goes back to the message box. `/reload` ends the old server first, because the memory may not hold two, and the conversation continues with the thinking as it was. |
| The servers end with the session | They hold whole models in memory. The CLI stops them when the session closes. A session killed before it can stop them (`kill`, `kill -9`, a crash) leaves them running: the next session ends them before it loads its own model. |
| The oldest turns leave in a block when the context fills | Above 80% of the context, whole turns leave, oldest first, until the conversation takes about half of it. The model only reports the size of the whole context, so each message is taken to hold the share of it that matches the share of the text it holds. The system prompt never leaves, and neither does part of a turn. One block at a time, instead of one message every turn, keeps the start of the conversation the same for many turns, so llama.cpp reuses what it already processed. When the model refuses the conversation anyway, the message is sent again with no earlier turns; a message too long even alone is not sent, and the earlier turns left out to try it come back. |
| Variables prefixed with `AGENT_CLI_` | Each name says which program it belongs to, so a variable exported for another tool is never picked up by accident. |
| Four tools, all for code | `read_file`, `write_file`, `edit_file` and `run_command` cover the work of a coding agent; anything else a command can do. They are offered to the model in the chat completions format, and `llama-server` hands back the calls in that same format, so no tool format is written for one model. |
| A tool that changes something waits for you | Writing or editing a file always asks first, and so does a command, unless it only reads (next rows); `y` or `n` answers. Reading asks only for a secret. A refusal, or `esc`, ends the turn: the model is not asked again, and the calls of its reply that did not run are told so. |
| A command that only reads runs without asking | Looking for files is most of an agent's work, and a question for each `ls` or `grep` would make every turn wait for you. A command runs without asking only when the CLI can tell, before running it, that it only reads and reaches no secret: each command in it is `pwd`, `ls`, `cat`, `head`, `tail`, `wc`, `du`, `mdfind`, `grep`, `rg` or `find`, alone or joined by `\|`, `&&`, `\|\|` or `;`; none has an option that runs a program, writes a file or follows links inside the folders it searches (`find -exec`, `find -delete`, `rg --pre`, `grep -R`…); and it has no `$`, backquote, brace or new line, no `[` or `#` out of quotes, and no operator other than those four and a redirect to `/dev/null` or into the other output (`2>&1`). Anything else asks. |
| Secrets ask, wherever they are | What a tool reads goes into the conversation, stays in the history file, and could leave the machine in a command you allow later, so the question guards the files that hold keys and passwords: anything in `.ssh`, `.gnupg`, `.aws` and `.agent-cli` (the history), and the files named `.env`, `.env.<anything>` and `.netrc`, in upper or lower case, as macOS opens `.ENV` as `.env`. Anywhere else, reading needs no answer, in the folder or out of it, so the model can look for a file on the whole machine. Every path is checked after links are followed, and every file a wildcard matches too. `grep -r` and `rg` read every file under the folders they search, so the CLI first looks through those folders: a secret at any depth, or more than 20,000 entries to look through, asks. With `--include='*.rs'`, grep only reads the files with that ending, and only those are looked at. The first loose word of a search is its pattern and not a folder, so `grep -r src` counts as a search of the folder it runs in; any word that could be a path is looked through as well. The list is not complete: a key kept anywhere else reads like any file. |
| Tools act from the folder you called `agentcli` in | Relative paths start there and commands run there, as they would in your shell. |
| Long files and outputs reach the model in parts | A file comes in parts of at most 500 lines and 40,000 characters, each telling where the next starts, so one read never fills a small context. A command's output keeps its last 20,000 characters, where errors and summaries usually are. A command gets no input, runs in a session of its own, and is ended after 120 seconds. |
| A turn whose tool results fill the context is kept | The tools already changed files, so the conversation keeps what they did, and the turn ends as a reply cut by the full context. The next turn cuts the oldest turns as usual. |
| The system prompt in a text file, with its path in a variable | Each user writes their own without touching the code. A file takes a prompt of any size, which would be awkward to write and to read inside `.env`. |
| A database only for history | It is the only thing that has to survive after the CLI closes, with the vectors the recall made of it. |
| History in SQLite, one file in your home folder | SQLite needs no server and is compiled into the program, and one file keeps the conversations of every folder, each under the folder it happened in, as the tools act on that folder. Each turn is saved when it ends, so closing or a crash loses at most the turn being written. Sessions open at the same time share the file, and one waits while another saves. The cut of the context leaves turns out of what goes to the model, never out of the history. The system prompt is not saved: it is a setting, and a conversation continued later uses the prompt of that day. |
| Recall of earlier turns as an opt-in, with a model of its own | The search compares vectors, one for each text, and a model made to write text does not give them: it gives a vector for each token. So the recall needs a second model, made for embeddings, which takes disk and memory, and nothing is searched until you give the path of one. A file that turns out not to be an embedding model is refused, with a line on the screen. |
| The embedding model runs on the processor, in a server of its own | A `llama-server` started for embeddings generates no text, so the two models cannot share one. The GPU is left to the model of the conversation, whose context was fitted to all that was free in it. The processor is enough for texts this short: on an Apple M4, EmbeddingGemma takes 0.01 seconds for a message, 0.05 for a turn of 100 tokens and 0.16 for the longest excerpt. llama.cpp would keep a second copy of the weights, laid out for the processor; without it (`--no-repack`) the server takes 310 MB less, and those texts at most 0.015 seconds more. It holds about 200 MB with turns of a usual length, and up to 610 once a text fills its context. |
| The embedding model loads with the first message | A session that sends nothing does not wait for it nor give it memory. Its server then stays up until the session ends. If it ends by itself, the search it was doing fails and says so, and the next message starts another one. |
| A turn is searched and recalled as one excerpt | The user's message and the model's last answer, without its thinking and without the results of its tools, cut at 1,500 characters: what the turn asked and what it concluded. Tool results are left out because they are often whole files. A turn kept with no reply is found by your message alone. Each excerpt and its vector are kept in the history file next to their turn, once for each embedding model, known by the name of its file, as the vectors of two models cannot be compared. |
| Each earlier turn is indexed once | The first message after the recall is turned on makes the vector of every earlier turn of the folder; from then on, a message makes only its own and the one of the turn before it. Each vector is saved as soon as it is made: a failure loses only the text it was about, and `esc` is seen between two texts. The texts go one in each request, because several in one take the same time on the same machine: measured with ten turns, 0.52 seconds either way. |
| The embedding model reads up to 512 tokens of a text | It is as much as many embedding models take, it keeps the memory of the second server small, and most excerpts fit in it: 1,500 characters of Portuguese were 388 tokens for EmbeddingGemma. A longer text loses what is past that, except its last token, which marks the end of the text: some models take the vector from it. |
| Up to three turns, and only close ones | The turns closest to the message, closest first, whose similarity (the cosine of the angle between the two vectors) is above 0.45. The turns the model still reads in the conversation are left out; those the cut left out can come back. The number was measured with EmbeddingGemma on 40 made-up turns of two folders, most of them in Portuguese, and 60 messages, 40 of them about one of the turns in other words. Above 0.45, 26 of those 40 messages brought back their turn, and 2 wrong turns came in all; above 0.4 it was 31 and 8 wrong ones, and above 0.5, 17 and 2. It was 0.4 before, and in real use three unrelated turns, between 0.40 and 0.44, misled the model: a wrong turn costs more than a missing one. Turns that are all about one project are harder to tell apart: in the folder made of them, only 8 of 16 messages brought back theirs above 0.4. The scale of the cosine changes from one embedding model to another, so another model may need another number. |
| The texts go to the embedding model as they are | Some of these models were trained with a prefix before each text, such as `task: search result \| query:`, and each has its own, so writing one here would tie the CLI to one model. With EmbeddingGemma it costs little: the right turn was the closest one for 37 of those 40 messages, and for 39 with the prefixes. |
| The vectors are compared inside SQLite, by `sqlite-vec` | `sqlite-vec` is an extension of SQLite, written in C, that gives SQL a cosine distance. The search is one query that compares the message with every vector of the folder in the history file and hands back only the closest three, so the CLI never holds the vectors in its memory, and a history that grows does not take the memory the model needs. Measured with vectors of 3,072 numbers: 6 ms with 1,000 turns, 20 ms with 5,000, and 220 ms with 55,000 (a file of 730 MB), with the process under 10 MB. The search is exact, so it reads every vector; an approximate index would only pay off far beyond that. The vectors stay in an ordinary table, as 32-bit floats, because the tables of `sqlite-vec` need the length of the vector written in them, and that length changes from one embedding model to another. It is compiled into the program, as SQLite is, so there is no extension to find or to install. |
| What was recalled goes at the start of the message, for that turn only | Between `<recalled>` tags, before what you wrote. Not in the system prompt, because a system prompt that changes every turn makes llama.cpp read the whole conversation again; and not as a message of its own, because the templates of some models refuse a system message in the middle or two user messages in a row. It is kept neither in the conversation nor in the history: each turn reads its own search, and a conversation continued with `-r` shows only what you wrote. The cost is that the next turn sends that message without what was recalled, so llama.cpp reads the conversation again from that message on, the last turn and the new one. The tokens kept for the cut leave out the share of what was recalled, as the next turn does not send it. When the conversation does not fit, what was recalled leaves first; if it still does not fit, the earlier turns leave too, as they would with no recall. |
| A search that fails does not stop the turn | The screen says why, and the model gets the message alone. |
| `agentcli -r` opens a list over the screen | The earlier conversations of the folder, the newest first: the arrows choose, `enter` continues one and `esc` starts a new one. The model loads after the choice. The one chosen is drawn back on the screen and goes to the model with the next message, with the size it had in the context, so the cut works as before. |

### The accepted cost

A model has to be loaded into memory, and it leaves memory when the CLI closes. That is why the CLI is a **session you enter and stay in**, not a command you call for each question. Every open terminal loads the model again.

The model runs in a second program, `llama-server`, that has to be installed apart from the CLI, as the installation above shows.

How good the replies and the tool requests are depends on how large a model your machine can hold.

With the recall on, a second model stays in memory, and each message waits for its search before the model starts. The first message after turning it on waits longer, as it also indexes every earlier turn of the folder.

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
- A command runs with no input and with no terminal, so it never draws over the screen, and `esc` ends it together with everything it started.
- What a tool returns can steer the model. The chat marks of the model's format written in a file (such as `<|im_start|>`) reach the model as real marks, so a file can pose as a message of the user. Asking before every change is what keeps such a file from acting through the model: read what a call does before you answer `y`.
