# Remote branches

State of `origin` on 2026-12-03, for the owner to decide what to keep. Nothing
was deleted. Pull requests here are squash-merged, so a merged branch is not an
ancestor of `main`; "merged" below means its pull request was merged and the
squash commit carries the same changes. Authors are the git author names of the
commits not on `main`, with `Co-Authored-By` trailers in brackets.

| branch | tip | merged? | pull request | commits not on `main` | commit authors |
|---|---|---|---|---|---|
| `main` | `dba100a` | default branch | n/a | 0 | see below |
| `claude/amazing-hamilton-7hqszu` | `4c39a13` | **no** | [#9](https://github.com/skape007-ult/grokking-visualiser/pull/9), open | 5 | Claude (5) |
| `claude/amazing-hamilton-7hqszu-circuit` | `4080263` | yes, as `a4732d2` | [#10](https://github.com/skape007-ult/grokking-visualiser/pull/10), merged | 6 | Claude (6) |
| `claude/amazing-hamilton-7hqszu-threads` | `52d3b29` | yes, as `dba100a` | [#11](https://github.com/skape007-ult/grokking-visualiser/pull/11), merged | 1 | Claude (1) |
| `claude/peaceful-albattani-8gjvcv` | `435f7be` | **no** | [#1](https://github.com/skape007-ult/grokking-visualiser/pull/1), closed unmerged | 4 | Claude (4) [Claude Opus 5.5] |
| `exp/less-data-long` | `b49c79c` | **no** | [#2](https://github.com/skape007-ult/grokking-visualiser/pull/2), closed unmerged | 2 | Claude (2) [Claude Opus 5.5] |
| `exp/wd-sweep` | `90aa4b3` | **no** | [#4](https://github.com/skape007-ult/grokking-visualiser/pull/4), closed unmerged | 4 | Claude (4) [Claude Opus 5.5] |
| `exp/wd-sweep-m3` | `1405b8f` | yes, as `4d91442` | [#5](https://github.com/skape007-ult/grokking-visualiser/pull/5), merged | 1 | Sahil Paliwal (1) [Claude Opus 5.5] |

`main` has 17 commits, with git author names Sahil Paliwal (10) and
skape007-ult (7).

The branch that adds this file, `docs/readme-sync`, is not in the table.

## Notes for the decision

- **The three closed, unmerged branches** hold the earlier cloud-CPU versions of
  the Fourier, less-data and weight-decay notes. `main` has the M3 reruns that
  replaced them (#6, #7, #5 and #8) and keeps selected cloud numbers for
  comparison. The full original notes and tables exist only on these branches
  and their pull requests.
- **`claude/amazing-hamilton-7hqszu`** (#9) edits the same README sections as
  `docs/readme-sync`, so merging both will conflict. The README is the
  only file it changes: an earlier commit on it edited `og:description` in
  `site/index.html`, and a later one (`2ab5815`) reverted that.
