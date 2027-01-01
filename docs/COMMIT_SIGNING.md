# Commit signing policy

## Why

A Git author name/email is just text anyone can set. A signed commit
proves the commit was made by whoever holds the private signing key
registered on the maintainer's GitHub account, and GitHub shows it as
**Verified**. Signing does not prove the code is safe — review and CI
still do that — it proves origin and that the commit was not altered
after signing.

## Policy

1. New commits to `main` should be signed with the maintainer's SSH
   signing key (below) and show as Verified on GitHub.
2. **Never** put a private signing key in this repository, in CI
   secrets, or in any automation. CI only *checks* signatures through
   the GitHub API (`scripts/check_commit_signatures.py`); it never
   signs. A signing key in CI would let anyone who can trigger CI
   forge "maintainer" commits, which defeats the purpose.
3. Published history is **not** rewritten to make old unsigned
   commits appear signed. History before this policy stays unsigned;
   the policy applies from adoption onward.
4. Commits created through the GitHub web UI are signed by GitHub
   itself. Commits pushed by API/app integrations may be unsigned;
   they are identified by the CI check until the maintainer's local
   signed workflow is the norm.

## One-time setup (maintainer's machine, SSH signing)

SSH signing is used instead of GPG: one key type, no keyring/agent
complexity, supported by Git ≥ 2.34 and GitHub.

```bash
# 1. Create a DEDICATED signing key (separate from any SSH login key),
#    with a passphrase. Keep the private key only on your machine.
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_signing -C "git signing"

# 2. Add the PUBLIC key to GitHub as a *signing* key:
#    GitHub → Settings → SSH and GPG keys → New SSH key →
#    Key type: "Signing Key" → paste contents of
#    ~/.ssh/id_ed25519_signing.pub
#    (A key added only as "Authentication Key" will NOT verify commits.)

# 3. Configure Git to sign commits and tags with it.
git config --global gpg.format ssh
git config --global user.signingkey ~/.ssh/id_ed25519_signing.pub
git config --global commit.gpgsign true
git config --global tag.gpgsign true

# 4. Make sure the commit email matches a verified email on the
#    GitHub account, otherwise GitHub will not mark it Verified:
git config --global user.email "<your verified GitHub email>"
```

On Windows, run the same commands in Git Bash; the key path is
typically `C:\Users\<you>\.ssh\id_ed25519_signing.pub`.

## Test it

```bash
git commit --allow-empty -m "test: signed commit"
git log --show-signature -1   # local check
git push
```

Then open the commit on GitHub: it must show a **Verified** badge.
If it shows "Unverified", the usual causes are: key added as
authentication instead of signing key, commit email not verified on
the account, or `gpg.format` not set to `ssh`.

## CI identification (what CI does and does not enforce)

The `tests` workflow runs `scripts/check_commit_signatures.py` for
the pushed/PR head commit. It queries the GitHub API's
`verification` field with the workflow's built-in token — no private
key, no extra secret — and:

- prints `VERIFIED <sha> (valid)` or `UNVERIFIED <sha> (unsigned)`,
- emits a `::warning::` annotation and a job-summary entry for
  unverified commits,
- exits non-zero on API failure (an uncheckable commit is never
  silently treated as verified).

By default this is **identification, not a gate**, so existing
unsigned automation does not break CI during the transition. To make
it a hard gate once local signing is routine, set the repository
variable `REQUIRE_VERIFIED_COMMITS=1`
(Settings → Secrets and variables → Actions → Variables); CI then
fails on any unverified head commit.

## GitHub enforcement (owner-only setting)

CI identification is not enforcement. Real enforcement is a GitHub
repository setting only the owner can change:

- Settings → Branches → Add branch protection rule for `main` →
  enable **"Require signed commits"** (and, recommended, "Require a
  pull request before merging" + required status checks), **or**
- Settings → Rules → Rulesets → New ruleset targeting `main` →
  enable **"Require signed commits"**.

Once enabled, GitHub itself rejects pushes of unsigned commits to
`main` — including from API integrations — so enable it only after
the signed local workflow above is tested, or legitimate automation
pushes will start failing.

What is enforced vs documented, plainly:

| Control | Enforced by | Status |
|---|---|---|
| CI identifies unverified head commits | GitHub Actions | In workflow |
| CI fails on unverified commits | GitHub Actions | Only if `REQUIRE_VERIFIED_COMMITS=1` |
| Unsigned pushes to `main` rejected | GitHub branch protection/ruleset | Owner must enable (above) |
| Maintainer signs locally | This document | Maintainer setup (above) |

## If the signing key is lost or compromised

Lost (no sign of misuse):

1. Generate a new signing key (setup steps 1–3).
2. Add the new public key to GitHub as a signing key.
3. Delete the old public key from GitHub. Note: commits signed with
   a deleted key may stop showing as Verified on GitHub — that is
   expected and is not a reason to keep a lost key registered.

Compromised (someone else may have the private key):

1. Delete the public key from GitHub immediately — this stops new
   commits signed with it from verifying as yours.
2. Generate and register a fresh key as above.
3. Audit recent commits on `main` for anything you did not make;
   a signature only proves key possession, so treat commits signed
   with the compromised key during the exposure window as untrusted
   and review their diffs.
4. Do not rewrite published history to hide the incident; document
   it in the repository instead.

Never share the private key, never commit it, and never add it to CI
to "fix" unsigned automation commits.
