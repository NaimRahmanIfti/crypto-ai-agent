# Security and recovery for the invite-only pilot

The application stays on loopback by default. An external hostname switches on the HTTPS checks and requires an enrolled administrator. This repository does not terminate TLS, operate an internet gateway, or authorize trading. Keep the service private until the deployment has passed the [review gate](pilot-preflight.md).

## Account and data boundaries

- The session selects each workspace. The paper export is disabled by default. Set `QUANT_PRIVATE_EXPORTS=1` only for a reviewed deployment. **Account → Download my paper trades** requires a password, a fresh authenticator code when enabled and a valid CSRF token. The route accepts no account selector. It returns an unencrypted JSON file with the account's simulated and shadow trade fields, excluding notes, plans, credentials and model reasoning. Protect the downloaded file. Disabling the feature cannot recall prior files or prevent a signed-in user from copying visible data.
- Administrators can manage invitations, reset links, account status and audit access. They cannot select another ledger through the export route. Administrators and infrastructure operators are trusted. An administrator can issue a password reset and the PostgreSQL service role can set the workspace context. Keep these privileges restricted.
- Market research, prediction journals and validation summaries are shared. Never store customer notes in shared research. The private paper database, authentication file, cache, local journal and backup volumes require encrypted storage and separate access controls. The SQLite file itself and portable snapshots are not encrypted as a whole.
- A factor setup expires after five minutes and belongs to the initiating session. Enabling or disabling the factor signs out existing sessions. Wait for the next code after login before a protected action. The server limits credential confirmations to five attempts per account per 15 minutes, including successful confirmations. Password changes and account disablement revoke sessions and outstanding reset links. HTTPS pilot startup clears all sessions.
- Use **Team** to review account changes, failed confirmations, CSRF denials and exports. Store audit data on protected volumes. This SQLite audit log is mutable and contains email addresses and client addresses. Configure retention, restricted external archival and alerts before onboarding customers. Do not log request bodies, query strings, cookies, invitation fragments or authentication headers at the proxy.

## Prepare a deployment

1. Stop writers and make a [verified backup](workspace-backup.md). Work on a disposable recovery copy first. Use a private, encrypted volume for state. Ensure any PostgreSQL DSN file is a regular owner-only file with no extra links. The container process runs as UID 10001.
2. Install `requirements.txt` and create a unique key **outside** the checkout, state, cache and backups. Keep a separate, recoverable key copy in a secret manager. The commands below assume a private directory already exists and the auth file is the intended offline copy.

```sh
umask 077
export QUANT_MFA_KEY_FILE=/secure/quant/mfa.key
python3 scripts/protect_mfa.py --create-key "$QUANT_MFA_KEY_FILE"
python3 scripts/protect_mfa.py --seal /secure/quant-state/auth.db
```

The create command refuses to overwrite a key. Use the original key for existing encrypted installations. Sealing updates existing authenticator seeds, checks that each decrypts for the correct account and clears sessions when records change. It does not erase prior backups or old filesystem snapshots. Without an existing auth database, skip sealing and create the administrator locally with the key configured. Keep the same key available at runtime.

3. On the private local instance enroll every active administrator under **Account → Two-step sign-in** and revoke any outstanding administrator invitations. Test a fresh login. Keep local-only bootstrap off the internet. Stop the service.
4. For Compose use `-f compose.yaml -f deploy/security.yaml` with `QUANT_MFA_KEY_PATH` pointing to the absolute host key file. The override sets the container key path. Add `-f deploy/postgres.yaml` only after a verified [database cutover](postgres-migration.md). Confirm file ownership **inside** the container. Do not relax permissions to fix a mount mismatch.
5. Set one exact DNS hostname and matching public origin. The example is illustrative.

```sh
export ALLOWED_HOSTS=pilot.example.org
export QUANT_PUBLIC_ORIGIN=https://pilot.example.org
export SECURE_COOKIES=1 QUANT_DEMO=0 QUANT_PAPER_AUTOSTART=0
export QUANT_PRIVATE_EXPORTS=0
```

6. Terminate HTTPS at a trusted reverse proxy. Preserve the canonical Host without a port. Strip incoming forwarded headers and set exactly one X-Forwarded-Proto header to https. Permit only the proxy to reach the backend. Block direct origin access and apply per-client request limits at the edge. The application sees the proxy address and its local IP login budget can affect multiple clients. Keep health checks internal on 127.0.0.1. Verify certificate validation and redirects with the actual domain. Do not expose the private AWS rehearsal host directly.
7. Run preflight with genuine approvals. Verify two isolated user accounts, administrator MFA, logout, rejection of a revoked session, download policy, log redaction and recovery from protected backups. Validate the real proxy, host security and monitoring independently. Keep the service offline if any gate fails.

## Recovery

If the key is missing or incorrect, stop startup and restore the matching key from protected escrow. A new key cannot decrypt existing accounts. Restore matching auth, account, journal, trial and optional PostgreSQL snapshots in isolation. Reconcile disabled accounts and revoked permissions since the backup. Keep exports and automatic scans off until verification. For suspected credential exposure isolate the host, revoke affected sessions, invalidate outstanding links and re-enroll affected factors under a replacement key on a clean system. Preserve access-controlled evidence.

## Reproduce the checks

Run `python3 scripts/test_full.py` with the [test dependencies](postgres-migration.md). For the separate Chrome check run `node scripts/security_browser.cjs` with PYTHON set to the project interpreter, PLAYWRIGHT_MODULE set to the installed Playwright package and CHROME_PATH set to a local Chrome binary. The script starts a synthetic server on an ephemeral loopback port. Use `python3 scripts/load_pilot.py` for the isolated performance run.

Guidance used for the review includes the OWASP [logging](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html) and [multifactor authentication](https://cheatsheetseries.owasp.org/cheatsheets/Multifactor_Authentication_Cheat_Sheet.html) checklists.
