# agent-CLI

A terminal agent that runs any GGUF model directly on your machine, or any model on OpenRouter. Models are configured through environment variables, and you switch between them without leaving the session.

> **Status:** early development. A session with a local model works: the screen opens at once, the model loads, alone or split with RPC servers, and its reply appears on the screen piece by piece. `/model` switches between the local model and the ones on OpenRouter, and `/think` chooses how much the model in use thinks. The model reads, writes and edits files and runs commands, and asks you first for anything that changes something. Every turn is saved in a history, and `agentcli -r` continues an earlier conversation of the folder. With an embedding model configured, each message also brings to the model the closest earlier turns of the folder.

## The idea

- **Local first.** By default the CLI starts `llama-server`, the server program of llama.cpp, with the model file on your machine, and stops it when the session ends. It answers only on this machine, and nothing leaves it unless you configure an API.
- **Any GGUF model.** The project was born to run ADA, the author's own model, but nothing in the code knows which model is running. Whatever changes from one model to another comes from outside, through an environment variable.
- **OpenRouter when you want it.** The same CLI can instead send the conversation to a model on OpenRouter. It is only used when you configure it, and when a local model is configured too, the session starts on the local one.
- **Switch models inside the session.** `/model` lists the models you configured, local and API, and switches between them. The conversation continues, and every model gets the same tools.
- **An agent, not just a chat.** The model can ask for a tool (read a file, run a command), and the CLI is the one that executes it.
- **Earlier conversations recalled, when you want it.** With an embedding model configured, each message is searched among the earlier turns of the folder, and the closest ones go to the model with it. The search runs on OpenRouter, so it is off unless you turn it on.
- **Your own system prompt.** A variable points to a text file with the system prompt, so you change how the agent behaves without touching the code.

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

With an API model there is no server to start: OpenRouter formats the conversation and generates. Both servers speak the same format, chat completions, so the CLI sends the conversation and reads the response piece by piece in the same way for both. Everything else is the same.

The conversation does not belong to any model. When `/model` switches to another one, the next model receives the same conversation and continues from where the previous one stopped.

The parts, by the role each one plays:

| Part | What it does |
|---|---|
| Session (`src/main.rs`) | The program itself, to be read first: opens the screen, loads the model, waits for each message, asks the model for a reply and runs the tools it asks for, until you quit. Each step is a call to one of the parts below. |
| Configuration | Reads the environment variables. It is the only place that reads them. |
| Model catalog | Lists the models that are available, the local one and the API ones, and hands over the one in use. |
| Loading | Local model only. Starts `llama-server` with the `.gguf`, on one machine or split across two, and stops it. |
| Generation | Sends the conversation to `llama-server` or to OpenRouter and returns the response piece by piece, read the same way for both. It never prints anything. |
| Conversation | Keeps the messages, which start with the system prompt, and the turn being made: what was recalled for it, the replies and the results of the tools. It drops the oldest turns when the context fills, and gives each turn to the history when it ends. |
| Turn | The steps of a turn, one function each: the search of earlier turns, a reply of the model, and the tools it asks for, once you allow them. |
| Tools | Reading, writing and editing a file, and running a command. Checks the arguments the model wrote, runs the call and returns the result, or the reason it failed, for the model to read. The same tools for every model. |
| History | Saves each turn as it ends, in a SQLite file in your home folder, and reads back the conversations of a folder for `agentcli -r`. It also keeps the vectors of the recall. |
| Recall | Only with an embedding model. Turns each message and each earlier turn of the folder into a vector on OpenRouter, and hands the conversation the turns closest in meaning to the message. |
| Commands | Session commands, which start with `/`: `/model` and `/think`. |
| Screen | The terminal: hands the session what you type and shows what the session tells it. |

## Configuration

Everything is set through environment variables, in a `.env` file that stays out of git. Copy `.env.example` to `.env` and fill in the values.

| Variable | Value | Required |
|---|---|---|
| `AGENT_CLI_MODEL_PATH` | Path to the `.gguf` file. A relative path starts at the project folder. | For the local model |
| `AGENT_CLI_RPC_SERVERS` | `ip:port` of the other machine. When empty, everything runs on a single machine. | No |
| `AGENT_CLI_API_KEY` | Secret key of your OpenRouter account | For API models |
| `AGENT_CLI_API_MODELS` | Names of the models on OpenRouter, written as OpenRouter lists them, separated by commas. The first one is the default. | For API models |
| `AGENT_CLI_SYSTEM_PROMPT_PATH` | Path to a text file with the system prompt. A relative path starts at the project folder. When empty, the project's default prompt is used. A file with no text is an error. | No |
| `AGENT_CLI_EMBEDDING_MODEL` | Name of an embedding model on OpenRouter, written as OpenRouter lists it. It turns on the recall of earlier turns and needs `AGENT_CLI_API_KEY`. When empty, nothing is searched. | No |

`/model` offers every model that is configured: the local one when `AGENT_CLI_MODEL_PATH` is filled in, and each name in `AGENT_CLI_API_MODELS`. The session starts on the local model when there is one, otherwise on the first API model.

## Design decisions

| Decision | Why |
|---|---|
| Local by default, served by `llama-server` | One command and it runs: the CLI starts the server with the model and stops it when the session ends. The local model and OpenRouter then speak the same format, chat completions, so the reply, the stop and the tool requests are read by one piece of code. And llama.cpp turns what a local model writes into tool requests in whatever layout that model was trained with; without it the CLI would need its own reader for each family of models. |
| GGUF models only, for local inference | It is the format in which practically every open model is distributed. A single loader covers all of them. |
| Rust on top of llama.cpp | Generation runs in C++ inside llama.cpp, so the language of the CLI does not make a model faster. Rust gives a single program with nothing to install beside it, which opens in under 0.1 seconds and takes about 10 MB of the memory the model needs, and a compiler that refuses a thread using what another one is changing. |
| The session runs in `main`, and the screen in a thread of its own | Whoever reads `main`, or puts a breakpoint in it, follows the whole session from top to bottom: nothing of it is hidden behind a callback or in another thread. The screen has to answer the keys and be drawn while the model writes, so it is the one that runs apart, with a second thread that reads the keyboard. Only the screen draws: `main` and the keyboard tell it what happened through one channel, and it takes one thing at a time from it. |
| The screen is built on cells, with `ratatui` | `ratatui` compares each drawing with the last one and sends the terminal only the cells that changed. What is above the cells is written here: splitting text into rows, Markdown, tables, scrolling, selecting text, the message box and the list. The rows of a reply are kept and made again only when its text or the width changes, so a long conversation does not slow the next reply. |
| No code written for one model | Code written for one specific model carries that model's quirks (conversation format, tool format). Here nothing may depend on which model it is: the chat template stored in the `.gguf` formats the conversation, and llama.cpp reads the model's tool requests. |
| A local model gets the largest context its machines hold, never above the one it was trained with | The context is not a setting: nobody should need to know that number to use a model. llama.cpp reserves the memory of the whole context when a model loads, and recent models are trained with contexts that take more memory than most machines have. So the CLI starts `llama-server` with `--fit`: llama.cpp works out, on this machine's GPU and on each RPC server, the largest context that fits in what each one has free, leaving 512 MiB free on each, never above the trained context and never below 4096 tokens. On a Mac llama.cpp only counts what its own process takes of the GPU, so another program that fills it, such as a second session with a local model, is not seen and the memory can run out at the first reply (see the next rows). When not even 4096 tokens fit, llama.cpp only writes a warning in its log and loads the model with 4096; a model the memory cannot hold then fails to load with llama.cpp's own error. An API model gets the size OpenRouter reports for it. |
| A model that can think is told to think | The chat template of some models has a switch, `enable_thinking`, that lets the model write its thinking before the answer; every request asks `llama-server` to give that switch to the template, on until `/think off`. A template with no such switch ignores it. `llama-server` hands the thinking apart from the answer, and the CLI puts it at the start of the reply, between `<think>` and `</think>`, the marks models of several families use; they are the only format fixed in the code, and the screen uses them to show the thinking apart from the answer. A small model may never end its thinking: `esc` stops it, and `/think off` turns its thinking off. With an API model the switch is OpenRouter's: every request asks for the reasoning effort chosen with `/think`, which starts at the highest the model accepts, and the thinking arrives between the same marks. The thinking of earlier replies is never given back to a model, local or on OpenRouter: only the answers are. |
| Flash attention is always on | Without it llama.cpp keeps a table of attention scores that grows with the context, and a long context takes far more memory. One case is known not to work: llama.cpp does not ask an RPC server what it can compute, so a server whose backend has no flash attention for the size of the model's attention heads ends `llama-server` at the first reply. |
| A local model that broke is opened again with `/model` | `llama-server` can end in the middle of a session, and when the memory of the GPU runs out on a Mac it goes on running but fails every reply until it is started again. The session stays open: the reply that failed says which of the two happened, and your message goes back to the message box. Choosing the model in use with `/model` loads it again, and closes the old server first, because the memory may not hold two. |
| The server of a local model ends with the session | It holds the whole model in memory. The CLI stops it when the session closes and when `/model` replaces the local model or loads it again. A session killed before it can stop it (`kill`, `kill -9`, a crash) leaves it running: the next session ends it before it loads its own model. |
| A single variable to split across two machines | If there is an address, it splits; if it is empty, it does not. A second on/off variable would store the same information twice and allow combinations that make no sense. |
| API models as an opt-in | They allow comparing a local model with a hosted one in the same CLI, with the same conversation and the same tools. There is no variable to choose between the two: the CLI offers whatever is configured. When both are, the session starts on the local model, because with an API the conversation leaves the machine. |
| OpenRouter as the only API | It serves models from almost every provider with a single key, and it reports the context size of each model, which the CLI needs to know where to cut the conversation. Most APIs do not report it. A model served by several providers gets the smallest context among them, because OpenRouter picks the provider of each request. |
| API requests only go to providers that keep no data | Every request tells OpenRouter to use only the providers it lists as Zero Data Retention and that do not train on what they receive. The rule is written in the code, not in a variable: a model no such provider serves is refused, and a mistyped name fails instead of reaching a provider that keeps the conversation. |
| Fast providers first | Providers of the same model stream at very different speeds: measured with the same request, one wrote about 200 tokens a second and another 5 to 8, slower than reading. OpenRouter balances its choice by price and keeps a conversation on the provider it picked, so a conversation could stay slow from start to end. Every request asks OpenRouter to put last any provider that streamed under 40 tokens a second in more than 1 of 10 requests of the last 5 minutes; it is a preference, so when every provider is that slow the request still runs. |
| The oldest turns leave in a block when the context fills | Above 80% of the context, whole turns leave, oldest first, until the conversation takes about half of it. The model only reports the size of the whole context, so each message is taken to hold the share of it that matches the share of the text it holds. The system prompt never leaves, and neither does part of a turn. One block at a time, instead of one message every turn, keeps the start of the conversation the same for many turns, so llama.cpp reuses what it already processed. When the model refuses the conversation anyway, the message is sent again with no earlier turns; a message too long even alone is not sent, and the earlier turns left out to try it come back. |
| Variables prefixed with `AGENT_CLI_` | The CLI only uses an API when a variable written for this CLI says so. A key exported for another tool, such as `OPENROUTER_API_KEY`, is never picked up by accident. |
| Switching models inside the session | Different tasks suit different models, and loading a local model is slow, so restarting the CLI just to switch would waste that time. |
| The same tools for every model | A model is chosen for how well it does the task, not for what it is allowed to do. |
| Four tools, all for code | `read_file`, `write_file`, `edit_file` and `run_command` cover the work of a coding agent; anything else a command can do. They are offered to the model in the chat completions format, and `llama-server` and OpenRouter hand back the calls in that same format, so no tool format is written for one model. |
| A tool that changes something waits for you | Writing or editing a file always asks first, and so does a command, unless it only reads (next rows); `y` or `n` answers. Reading asks only for a secret. A refusal, or `esc`, ends the turn: the model is not asked again, and the calls of its reply that did not run are told so. |
| A command that only reads runs without asking | Looking for files is most of an agent's work, and a question for each `ls` or `grep` would make every turn wait for you. A command runs without asking only when the CLI can tell, before running it, that it only reads and reaches no secret: each command in it is `pwd`, `ls`, `cat`, `head`, `tail`, `wc`, `du`, `mdfind`, `grep`, `rg` or `find`, alone or joined by `\|`, `&&`, `\|\|` or `;`; none has an option that runs a program, writes a file or follows links inside the folders it searches (`find -exec`, `find -delete`, `rg --pre`, `grep -R`…); and it has no `$`, backquote, brace or new line, no `[` or `#` out of quotes, and no operator other than those four and a redirect to `/dev/null` or into the other output (`2>&1`). Anything else asks. |
| Secrets ask, wherever they are | What a tool reads goes into the conversation, and with an API model it leaves the machine, so the question guards the files that hold keys and passwords: anything in `.ssh`, `.gnupg`, `.aws` and `.agent-cli` (the history), and the files named `.env`, `.env.<anything>` and `.netrc`, in upper or lower case, as macOS opens `.ENV` as `.env`. Anywhere else, reading needs no answer, in the folder or out of it, so the model can look for a file on the whole machine. Every path is checked after links are followed, and every file a wildcard matches too. `grep -r` and `rg` read every file under the folders they search, so the CLI first looks through those folders: a secret at any depth, or more than 20,000 entries to look through, asks. With `--include='*.rs'`, grep only reads the files with that ending, and only those are looked at. The first loose word of a search is its pattern and not a folder, so `grep -r src` counts as a search of the folder it runs in; any word that could be a path is looked through as well. The list is not complete: a key kept anywhere else reads like any file. |
| Tools act from the folder you called `agentcli` in | Relative paths start there and commands run there, as they would in your shell. |
| Long files and outputs reach the model in parts | A file comes in parts of at most 500 lines and 40,000 characters, each telling where the next starts, so one read never fills a small context. A command's output keeps its last 20,000 characters, where errors and summaries usually are. A command gets no input, runs in a session of its own, and is ended after 120 seconds. |
| A turn whose tool results fill the context is kept | The tools already changed files, so the conversation keeps what they did, and the turn ends as a reply cut by the full context. The next turn cuts the oldest turns as usual. |
| The system prompt in a text file, with its path in a variable | Each user writes their own without touching the code. A file takes a prompt of any size, which would be awkward to write and to read inside `.env`. |
| A database only for history | It is the only thing that has to survive after the CLI closes, with the vectors the recall made of it. |
| History in SQLite, one file in your home folder | SQLite needs no server and is compiled into the program, and one file keeps the conversations of every folder, each under the folder it happened in, as the tools act on that folder. Each turn is saved when it ends, so closing or a crash loses at most the turn being written. The cut of the context leaves turns out of what goes to the model, never out of the history. The system prompt is not saved: it is a setting, and a conversation continued later uses the prompt of that day. |
| Recall of earlier turns as an opt-in, with a variable of its own | To be searched, the message and the turns of the folder are sent to OpenRouter, even when the conversation runs on the local model. So the key alone never turns the search on, as it may be there only for API models, and an embedding model named without a key ends the program at start, instead of a search that is off without telling. Requests go only to providers that keep no data, as for the API models. |
| A turn is searched and recalled as one excerpt | The user's message and the model's last answer, without its thinking and without the results of its tools, cut at 1,500 characters: what the turn asked and what it concluded. Tool results are left out because they are often whole files. Each excerpt and its vector are kept in the history file next to their turn, once for each embedding model, as the vectors of two models cannot be compared. |
| One request per message, once the folder is indexed | The request that turns the message into a vector also carries up to nine turns that have none yet. Any other turn without a vector goes in later requests, ten texts each, and each request is saved as soon as it returns: one that fails loses only itself, and `esc` is seen between two of them. The first message after the recall is turned on indexes every earlier turn of the folder; from then on, a message carries only the turn before it. A turn kept with no reply is found by your message alone. |
| Up to three turns, and only close ones | The turns closest to the message, closest first, whose similarity (the cosine of the angle between the two vectors) is above 0.6. Measured with `google/gemini-embedding-001`, turns about the same subject gave 0.77 to 0.80 and unrelated ones 0.42 to 0.57. The scale of the cosine changes from one embedding model to another, so another model may need another number. The turns the model still reads in the conversation are left out; those the cut left out can come back. |
| The vectors are compared inside SQLite, by `sqlite-vec` | `sqlite-vec` is an extension of SQLite, written in C, that gives SQL a cosine distance. The search is one query that compares the message with every vector of the folder in the history file and hands back only the closest three, so the CLI never holds the vectors in its memory, and the memory a local model gets is not taken by a history that grows. Measured with vectors of 3,072 numbers: 6 ms with 1,000 turns, 20 ms with 5,000, and 220 ms with 55,000 (a file of 730 MB), with the process under 10 MB. The search is exact, so it reads every vector; an approximate index would only pay off far beyond that. The vectors stay in an ordinary table, as 32-bit floats, because the tables of `sqlite-vec` need the length of the vector written in them, and that length changes from one embedding model to another. It is compiled into the program, as SQLite is, so there is no extension to find or to install. |
| What was recalled goes at the start of the message, for that turn only | Between `<recalled>` tags, before what you wrote. Not in the system prompt, because a system prompt that changes every turn makes llama.cpp read the whole conversation again; and not as a message of its own, because the templates of some models refuse a system message in the middle or two user messages in a row. It is kept neither in the conversation nor in the history: each turn reads its own search, and a conversation continued with `-r` shows only what you wrote. The cost is that the next turn sends that message without what was recalled, so llama.cpp reads the conversation again from that message on, the last turn and the new one. The tokens kept for the cut leave out the share of what was recalled, as the next turn does not send it. When the conversation does not fit, what was recalled leaves first; if it still does not fit, the earlier turns leave too, as they would with no recall. |
| A search that fails does not stop the turn | The screen says why, and the model gets the message alone, so a local model keeps working with no network. `esc` during the search does not cut the request short: the turn ends as soon as the search returns, before the model is asked. |
| `agentcli -r` opens a list over the screen | The earlier conversations of the folder, the newest first: the arrows choose, `enter` continues one and `esc` starts a new one. The model loads after the choice. The one chosen is drawn back on the screen and goes to the model with the next message, with the size it had in the context, so the cut works as before. |

### The accepted cost

A local model has to be loaded into memory, and it leaves memory when the CLI closes. That is why the CLI is a **session you enter and stay in**, not a command you call for each question. Every open terminal loads the model again.

The model runs in a second program, `llama-server`, that has to be installed apart from the CLI, as the installation below shows.

With an API model, what the model thinks is billed as output, and a model starts with as much thinking as it accepts until `/think` chooses less.

With the recall on, each message waits for the search before the model starts: about 1.2 seconds with `google/gemini-embedding-001`. The first message after turning it on also indexes the earlier turns of the folder, ten at a time; a dozen turns took 3.8 seconds.

## Running on two machines

When the model does not fit on one machine, llama.cpp can split its layers with another one over the network (RPC). This works for any GGUF, with the one exception described under flash attention in the design decisions, and by default llama.cpp divides the layers according to the free memory of each machine.

The other machine must be running `ggml-rpc-server`, a program that ships with llama.cpp. The CLI does not start it for you. It has to come from the same version of llama.cpp as the `llama-server` of this machine: the RPC protocol changes between versions, and a server that speaks another version is refused. An RPC server serves one program at a time, so it cannot be shared by two sessions: before loading, the CLI asks it for its device, and one that takes the connection and does not answer within 15 seconds is reported as busy instead of holding the load forever.

> **Warning:** `ggml-rpc-server` has no authentication, and llama.cpp itself warns never to run it on an open network. Use it only on a network you trust. By default the CLI runs on a single machine.

## Installation

Requires [Rust](https://rustup.rs) (tested with 1.100), a C compiler for SQLite (on macOS, `xcode-select --install`) and, for a local model, `llama-server` on the PATH.

```bash
cargo build --release
```

This leaves the whole program in `target/release/agentcli`. To call it by its name from any folder, make an alias to that file in your shell, or run `cargo install --path . --locked`, which copies it to `~/.cargo/bin`. Wherever you call it from, it reads the `.env` of this folder: the path of the folder is written in the program when it is built, so build it again after moving the folder.

The CLI passes options to `llama-server` that change between versions of llama.cpp, and it is tested with commit `709fe75`. Build that version from the sources:

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 709fe75
cmake -B build -DBUILD_SHARED_LIBS=OFF -DGGML_RPC=ON -DLLAMA_OPENSSL=OFF
cmake --build build --config Release --target llama-server
sudo cp build/bin/llama-server /usr/local/bin/
```

Metal is on by default on a Mac; for an NVIDIA GPU add `-DGGML_CUDA=ON` to the first `cmake`. `-DGGML_RPC=ON` is only needed to split across two machines, and `-DBUILD_SHARED_LIBS=OFF` makes a single file that can be copied anywhere on the PATH. `/usr/local/bin` is already on the PATH on macOS and Linux and is the usual folder for programs built by hand.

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
| `/model` | Lists the configured models, numbered, and marks the one in use. |
| `/model <number or name>` | Switches to that model. The conversation continues with it, and a local model that is replaced leaves memory. The model in use is loaded again, for when it broke. |
| `/think` | Tells how much the model in use thinks and the choices it has. |
| `/think <choice>` | Chooses it: `on` or `off` for a local model, an effort from `none` to `max` for a model on OpenRouter. Each model keeps its choice during the session. |

What the model thinks before it answers is shown above the reply, in a muted color. A click on a link opens it in the browser. Each tool a reply asks for is shown under it: its name, what it acts on, the lines it would add (`+`) or remove (`-`), and, once it ran, a short summary of its result. The status line shows how much of the model's context the conversation takes, as a share and in tokens. With the recall on, a muted line under your message says how many earlier turns the model reads with it, or a line in the warning color says why the search failed.

## Security

- The `.env` file stays out of git. A machine address is private data, and an API key is a secret.
- No path, private address or key is written in the code. The only addresses in it are OpenRouter's and `127.0.0.1`.
- The server of a local model answers only on `127.0.0.1`, and only to requests with the key the session makes for it when it starts. The key reaches the server through its environment, which other users of the machine cannot read, and not through its command line, which they can; nothing else of the session's environment reaches it, the OpenRouter key included. The requests to it ignore any proxy set in the environment, so the key and the conversation never leave the machine.
- The log of that server, and the files that tell which session started each server, live in a folder of the temporary folder that only your user can open (`agent-cli-<your user id>`). On Linux, where every user shares the temporary folder, the CLI refuses a folder another user made or can write to.
- An API model is only used when no local model is configured or when you pick one with `/model`. From then on, the conversation, including the system prompt, is sent to OpenRouter, and only to providers that keep no data.
- The recall of earlier turns is on only when `AGENT_CLI_EMBEDDING_MODEL` is set. Then each message, and every earlier turn of the folder (your message and the model's last answer, up to 1,500 characters), is sent to OpenRouter to be turned into a vector, also when the conversation runs on the local model, and only to providers that keep no data.
- A system prompt with personal content belongs in a file that stays out of git.
- The history, `~/.agent-cli/history.db`, holds every conversation, with what the tools read and what the commands wrote, and the excerpts and vectors of the recall. The file and its folder are created readable only by your user.
- No connection to the history can load an extension of SQLite. The functions of `sqlite-vec` are compiled into the program, and only the connection of the search has them.
- A link in a reply opens only when you click it, and only if it is a web address (`http` or `https`), so a reply cannot make a file or another program open.
- Splitting across two machines is off by default, for the reason explained above.
- The model only asks; the CLI is the one that executes. Writing or editing a file always waits for `y`, and so does reading a secret (`.ssh`, `.gnupg`, `.aws`, the history, `.env` and `.netrc` files). A command waits too, unless the CLI can tell it only reads and reaches no secret. Any other file, anywhere on the machine, is read with no question and goes to the model.
- A command runs with no input and with no terminal, so it never draws over the screen, and `esc` ends it together with everything it started.
- What a tool returns can steer the model. With a local model, the chat marks of its format written in a file (such as `<|im_start|>`) reach the model as real marks, so a file can pose as a message of the user. Asking before every change is what keeps such a file from acting through the model: read what a call does before you answer `y`.
