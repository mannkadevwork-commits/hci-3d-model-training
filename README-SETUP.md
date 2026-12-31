# HCI 2.1 Training Repository CI/CD Setup

This patch adds `.github/workflows/training-deploy.yml` to the standalone `hci-3d-model-training` repository.

## Deployment behavior

- Pull requests to `main` run Python syntax, required-file, shell-script, and deployment-archive checks. PRs do not deploy.
- Pushes to `main` run the same validation, package `HCI_2.1/`, transfer the archive to the existing VPS, and invoke the already-installed `/usr/local/sbin/hci-training-deploy.sh`.
- The workflow packages source only. Model weights, `.env` files, datasets, runs, and generated artifacts are excluded.
- The server-side deployment script continues to use the existing HCI 2.1 runtime directory, persistent storage, Python environment, and `hci-training` service.

## GitHub environment secrets

Create a GitHub Actions environment named `production` in the new repository and add these environment secrets:

- `DEPLOY_HOST` = `103.212.137.8`
- `DEPLOY_PORT` = `22`
- `DEPLOY_USER` = `hci-deploy`
- `DEPLOY_SSH_KEY` = the existing private key used by the successful HCI training deployment
- `DEPLOY_KNOWN_HOSTS` = the previously verified SSH known-hosts entry

The `production` environment is referenced by the workflow. Repository-level secrets can also be used, but environment secrets are preferable for this production deployment.

## Server prerequisites

The existing VPS setup must already include:

- `/usr/local/sbin/hci-training-deploy.sh`
- `/home/hci-deploy/training-incoming/`
- `/var/backups/hci-training-cicd/`
- sudoers permission for `hci-deploy` to run the deployment script
- the existing `/opt/hci-training-venv` and `hci-training.service`

These were installed during the earlier HCI 2.1 deployment setup; do not recreate the training environment or replace the datasets/checkpoints.

## Initial rollout

1. Add this workflow on a setup branch in `hci-3d-model-training`.
2. Push and open a PR to `main`.
3. Confirm `Validate and package HCI 2.1` succeeds.
4. Create the `production` environment and configure the five secrets.
5. Merge the PR. The `main` push will run the deployment job.
6. Check the GitHub Actions run and the VPS service/health endpoint.

After the first successful deployment from this repository, remove or disable the training workflow in the old `bim-project` repository. Otherwise, pushes to that old repository's `main` branch can still redeploy the old training source over the newer standalone repository deployment.
