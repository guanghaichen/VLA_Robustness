# Project preferences

- Use the existing conda environment named uu on both servers. Keep simulator versions identical using configs/simulation_versions.json; do not create extra environments without an explicit user request.
- Evaluation runs must not save videos by default. Keep per-episode JSON, aggregate metrics and logs. Save video only when the user explicitly asks.
- After a requested long-running job is confirmed running, do not continuously poll or monitor it unless the user asks for monitoring. Report the launch and paths, then yield.
- Synchronize project code between the two servers through git@github.com:guanghaichen/VLA_Robustness.git. Keep model/data artifacts and private host configuration outside Git.
