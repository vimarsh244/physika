Phase 1: Make stable/alpha phyk

- [ ] phyk alpha release v0.0.1, patch all bugs, improve verbosity of error messages, using patchfile
- [ ] swarm-arena integration
- [ ] frontierphysics style harness (using swarm-arena)
- [ ] have 3 tasks, i.e. make/reason using .phyk files a) use bespoke tool b) reimpl bespoke tools/paper in phyk c) run "pure" phyk
- [ ] freeze v0.0.2 

Phase 2: Make enhanced phyk without breaking phase 1

- [ ] qmech extension as a folder/ELF (give big prompts for each tool etc) qcd.phyk, qft.phyk
- [ ] common folder, inner product 
- [ ] misc folders as needed -- provide strong inductive biases via imports from folders/builtins
- [ ] and once we do this, we can decide things to shift into runtime.py `permanently` (huggingface)

Phase 3: Runs, results plot some metric/perf tasks: [IPhO, FrontierPhysics, OpenRSI-Physics, CritPt], network access

- [ ] closed LLM + python (astra 6.3)
- [ ] open LLM + python (qwen latest 27B, 3B, 8B)
- [ ] closed LLM + phyk (astra 6.3)
- [ ] open LLM + phyk (qwen latest 27B, 3B, 8B)

#todo -- define base, contributions to phyk, choose one non physics open llm, choose one physics rl/sfted llm 


Story:

- we are ml ppl brain approaching these physics tasks with our differentable GPU accelerated phyk, and answer whether "Is more phyk more better?"
- for final outputs, lines to read is lesser, tokens, cost, ez to read eqns and scientists dont care about torch syntax - interp
- frontierphysics, rubric implement and analyse base v/s phyk
- phyk type checks, CIC etc, Verifiable at both agent level and code level (future work RL maxx)
- anthropic, stealing in qmech, and unreliable 

Models:

1. GPT astra 6.3
2. https://prime-rl.github.io/P1/, https://huggingface.co/PRIME-RL/P1-30B-A3B, https://huggingface.co/PRIME-RL/P1-235B-A22B
3. Qwen latest 27B, 8B, 3B

