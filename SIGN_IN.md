# Sign-in with Microsoft

The analyst app can require everyone to sign in with their Microsoft work
account, the same one Penn State Health staff use for Outlook and Teams. It uses
OpenID Connect, the standard behind "Sign in with Microsoft": the app sends
people to Microsoft's sign-in page, Microsoft confirms who they are, and the
app keeps only their name, email and Microsoft ID in a signed session cookie.
The app never sees a password, and Microsoft's own rules (multi-factor sign-in,
disabled accounts) apply.

Sign-in is **off** unless it is configured, so the local single-user app works
as before.

What it does when on:

- Every page needs sign-in. A session lasts 8 hours (`MIDAS_SESSION_HOURS`).
- The sidebar shows who is signed in. Their **Profile** page lists their
  reviews and their recent activity, and has **Sign out**.
- Each decision on a report shows who saved it ("Saved by Dana Reviewer on ...").
- The audit log records the person's email for every sign-in, sign-out,
  report opened, decision saved, upload and theme rename.

Not built yet: **roles** (analyst, manager, admin). Everyone who can sign in can
use the whole app, so limit who can sign in on Microsoft's side (step 6).

## Setup

Setup needs someone with permission to register apps in the organization's
Microsoft Entra directory; at Penn State Health, that is its IT team. For
testing, any Microsoft Entra directory that allows app registration works,
for example the free one included with an Azure account.

1. Go to <https://entra.microsoft.com>, then **Applications → App registrations
   → New registration**.
   - **Name:** `MIDAS analyst app`
   - **Supported account types:** *Accounts in this organizational directory
     only (single tenant)*.
   - **Redirect URI:** platform **Web**, `http://localhost:8000/auth/callback`.
     When the app is hosted, use its address instead, e.g.
     `https://midas.pennstatehealth.example/auth/callback`.
   - Click **Register**.
2. On the app's **Overview** page, copy the **Application (client) ID** and the
   **Directory (tenant) ID**.
3. Under **Authentication**, add a second Web redirect URI,
   `http://localhost:8000/auth/signed-out`. This is where people land after
   signing out.
4. Under **Certificates & secrets → Client secrets → New client secret**, add
   one and copy its **Value**. It is shown only once.
5. Create the file `analyst_app/.env.auth` with these lines. Git ignores this
   file, and the release packager and Docker builds leave it out:
   ```
   MIDAS_OIDC_TENANT=<Directory (tenant) ID>
   MIDAS_OIDC_CLIENT_ID=<Application (client) ID>
   MIDAS_OIDC_CLIENT_SECRET=<client secret Value>
   MIDAS_AUTH_BASE_URL=http://localhost:8000
   MIDAS_SESSION_SECRET=<any long random text>
   ```
   To generate a session secret: `python3 -c "import secrets; print(secrets.token_urlsafe(32))"`.
6. Optional, but recommended until roles exist: in **Enterprise applications →
   MIDAS analyst app → Properties**, set **Assignment required** to *Yes*.
   Then add the people (or a group) allowed to use the app under **Users and
   groups**. Anyone else gets Microsoft's "not assigned to this app" message.
7. Start the app (`./start_app.sh`, or `./start_app.sh --demo`) and open
   **http://localhost:8000**. Use `localhost`, not `127.0.0.1`: Microsoft only
   sends people back to the exact address registered in step 1.

To turn sign-in off again, delete `analyst_app/.env.auth` or empty its
`MIDAS_OIDC_CLIENT_ID=` line.

## Where the audit log is

- **In the app:** each person sees their own activity on their **Profile**
  page, and each report shows who saved each decision. Once roles exist, the
  usual next step is an admin-only **Audit log** page listing everyone's
  activity, with filters by person, report and date.
- **Behind the app:** the full record is the `audit_log` table in the app's
  database. Each entry has the action, an internal ID (never report text),
  the person's email and the time. In a hospital, IT would usually copy this
  record into its security monitoring system, where compliance staff already
  review access.

## Hosted use

- Register the app in the hospital's own directory (single tenant), with the
  hosted HTTPS address as the redirect URI.
- Set `MIDAS_AUTH_BASE_URL` to that HTTPS address. The session cookie is then
  sent over HTTPS only.
- Set a fixed `MIDAS_SESSION_SECRET` and keep it in the hospital's secret
  store. Without one, everyone is signed out whenever the app restarts.
- Use **Assignment required** (step 6) to decide who may use the app.
- Hosting, HIPAA and what else is needed before real reports go in:
  [DEPLOYMENT.md](DEPLOYMENT.md).
- Another OpenID Connect provider (Okta, Ping, Keycloak) also works: set
  `MIDAS_OIDC_METADATA_URL` to its `/.well-known/openid-configuration` address
  instead of `MIDAS_OIDC_TENANT`.
