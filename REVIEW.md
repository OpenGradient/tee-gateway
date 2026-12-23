# Review instructions

These are for automated reviews of pull requests. A review advises the author.
It never decides whether a pull request can merge.

## What to report

Report a problem only if you can name the input or state that triggers it and
what goes wrong for a user, for the business or for data. Check it against the
code around the change first, not only the diff. Most pull requests should get
no comments, and that is a good result.

Look hardest for:

1. **Bugs** that break a request, cut off a stream, leak a thread or connection,
   or take the enclave down.
2. **Billing mistakes.** A model or token type priced below what its provider
   charges, usage missing from the cost calculation, a failed request that
   settles, or a successful one that doesn't.
3. **Breakage for existing clients.** Installed clients and SDKs keep sending old
   requests. Report a removed model name, a renamed or newly required field, a
   changed response or error shape, and any change to what goes into the signed
   request or output hash.
4. **Privacy and verifiability.** Prompt or completion text in logs, errors or
   plaintext headers. Fetching a URL a client supplied. A floating version of
   anything built into the image, which would make the measurements change on
   their own.

A stale `measurements.txt` has its own check, so don't report it.

## What not to report

- Style, naming, formatting, comment wording, refactoring ideas, or the size or
  description of the pull request.
- Missing tests, unless the untested code moves money or deletes data.
- Anything lint, type checks or the test suite already catches.
- Something the description already says is known, accepted or left out.
- Problems that were there before the change, unless it makes them worse.
- `AGENTS.md`, `CLAUDE.md` and `CONTRIBUTING.md` guide the author. Breaking one
  of their rules is worth reporting only if it causes a problem listed above.

## How to write a finding

At most five, the most serious first. Two or three sentences each: what
happens, when it happens, and the smallest fix. If you are not sure, say what
would settle it. Never quote keys, customer data or prompts.
