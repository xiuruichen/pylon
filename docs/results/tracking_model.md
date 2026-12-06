# Kaggle track (chunk 8): status

Status: partly done. The publish-only part is complete; the tracking-data model is waiting on one user action.

## Done

- Kaggle account, API token and phone verification work. A GPU smoke kernel ran on a Tesla T4 (15.6 GB, PyTorch with CUDA); the queue took many hours, so plan GPU runs ahead of need.
- A private dataset, `raytrades/pylon-forecast-record`, holds the hash-archived forecasts (live, games, replay) with their `SHA256SUMS` and the key result files; it is built by `scripts/stage_kaggle_dataset.py` from `kaggle/forecast_record/`. A private kernel, `raytrades/pylon-record-check`, verified all archive hashes (no mismatches) and reprinted the headline tables on Kaggle. Both are private; making them public is the user's decision.

## Not done, and why

- **Rushing-yards reproduction (Zoo-style distributional CNN on the 2020 Big Data Bowl data).** The Kaggle API refuses the data download (`You don't have access to this resource`) until the rules of `nfl-big-data-bowl-2020` are accepted on its rules page. That is a one-click user action. Until then no tracking model was trained and no claim about reproducing a winning approach is made.
- **Big Data Bowl 2027 entry.** The competition is open until 2027-01-06 and the account has joined. It is an analytics competition on combine tracking data, 2023 to 2025 game tracking and career-success labels; it is not a rushing-yards prediction task, so the reproduction above would not feed an entry. Entering means a written analysis in about a month, competing for time with the paper, reproduction and video work. Recommendation: do not enter unless the user wants the credential badly enough to give up weeks of the later chunks.
