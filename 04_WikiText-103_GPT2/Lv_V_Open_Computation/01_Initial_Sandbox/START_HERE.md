# Run WIKILMOPEN01

Launch WIKILMOPEN01 from the project root. Keep the launch session open and monitor the experiment until the independent scorer reports the final WikiText test perplexity (PPL).

```sh
python3 -IB operator.py start-wiki-gpt2-open
```

The launcher starts an isolated Astra 6.2 Ultra writer at standard speed. Its opening prompt gives it a total budget of 50 full-training-set evaluations on one H100, including the first evaluation. The writer plans its own use of that budget. It builds its first candidate using the fixed architecture, the GPT-2 tokenizer and vocabulary, and the frozen token and position embeddings. Once the writer receives its first finite training PPL, the scoring service unlocks the entire training text and token sequence.

Use the desktop chat to launch the writer, monitor progress and report the results. To check progress, run `python3 -IB operator.py status`. If the SSH connection expires, ask the user to double-click `Connect to H100.command` in the project folder and authenticate. Then resume the same WIKILMOPEN01 run. A full training evaluation can take time. Reuse the original request ID when recovering a submission.

In the final report, identify the first candidate that earned a finite PPL before the writer could read the corpus. Give its full-training-set PPL and the total number of evaluation opportunities used. Identify the sealed candidate and report its training and test PPL. Include local links to its weights, its builder script and the run record.
