# smart-tinmen-website

The marketing website of **Smart Tinmen**, a studio that builds working
prototypes for real-world robotics, connected devices and ecological
monitoring. Live at [smarttinmen.com](https://smarttinmen.com).

It is a small Rails app with a single page: `PagesController#home` renders
`app/views/pages/home.html.erb`, which is assembled from one partial per
section. The public site has one model, `DailyCount` (the cookie-free
counter, see [Counter](#counter)).

## Stack

- Ruby 3.3.14 (`.ruby-version`), Rails 8.1
- Sprockets + importmap-rails (no Node build step), Turbo, Stimulus
- PostgreSQL (`pg` gem)
- Puma
- Hosted on Heroku (app `smart-tinmen-website`, stack heroku-24)

## Project layout

| Path | What lives there |
| --- | --- |
| `app/views/pages/` | `home.html.erb` and one partial per section (header, hero, services, work, record, process, team, contact, footer), plus `sitemap.xml.erb` |
| `app/assets/stylesheets/home.css` | All page styles |
| `app/javascript/controllers/` | Stimulus controllers (`clipboard_controller.js` copies the contact email) |
| `app/assets/images/logo.svg` | **Source of the logo.** Every logo, favicon, apple-touch and android PNG in `app/assets/images/` is rendered from it |
| `design/og-image.html` | **Source of the link-preview image** `app/assets/images/og-image.png` (1200x630) |
| `app/views/layouts/application.html.erb` | Page title, meta description, Open Graph / Twitter tags |
| `notebooks/` | Legacy Python notebook that drew the previous logo. Not used at runtime, and superseded by `logo.svg` |

## Run it locally

Prerequisites: Ruby 3.3.14 and a running PostgreSQL server that your user can
connect to.

```sh
bin/setup      # bundle install, prepare the database, then start the server
# or, step by step:
bundle install
bin/rails db:prepare
bin/dev        # http://localhost:3000
```

## Tests and checks

These are the commands CI runs (`.github/workflows/ci.yml`) on pushes to
`master` and on pull requests:

```sh
bin/rails db:test:prepare test test:system   # needs PostgreSQL (and Chrome for system tests)
bin/rubocop                                  # style (rubocop-rails-omakase)
bin/brakeman --no-pager                      # security static analysis
bin/importmap audit                          # JS dependency vulnerabilities
```

## Editing content

- Text for each section: the matching partial in `app/views/pages/`.
- Styles: `app/assets/stylesheets/home.css`.
- Title, description and link-preview tags: `app/views/layouts/application.html.erb`.
- Sitemap: `app/views/pages/sitemap.xml.erb` (served at `/sitemap.xml`).

## Counter

The public site counts a few things per day, with no cookies and nothing
about the visitor: only a date, a fixed key and a number are stored
(table `daily_counts`, model `app/models/daily_count.rb`).

- `page_view`, `linkedin_referral`: counted by the server on a human `GET /`
  (crawlers, link previews, scripts, prefetches and `HEAD` are skipped).
  A visit counts as from LinkedIn when the referrer is LinkedIn or the link
  carries `?utm_source=linkedin` / `?ref=linkedin`.
- `start_project_click`, `mail_link_click`, `copy_address_click`,
  `field_lab_sow`: sent by the browser as `POST /count` with `{"key": "..."}`
  (`CountsController`: same-origin only, rate-limited, answers 204).

Read it with:

```sh
bin/rails counter:report            # last 30 days, one row per day plus a total
bin/rails counter:report DAYS=7     # any window from 1 to 366 days
heroku run -a smart-tinmen-website -- bin/rails counter:report DAYS=7   # production
```

In production every query has a 5 second `statement_timeout`
(`DB_STATEMENT_TIMEOUT`, see `config/database.yml`); the report is well
within it. For a long one-off (a data fix, a big console query) turn it off
for that run only: `heroku run -a smart-tinmen-website -- env DB_STATEMENT_TIMEOUT=0 bin/rails ...`.
The release phase already runs migrations with `DB_STATEMENT_TIMEOUT=0`.

The counts are **indicative**, not exact: the Origin check stops other
websites, not scripts, bot filtering is by user agent only, and our own
visits are counted too.

## Logo and link-preview image

- **Logo:** edit `app/assets/images/logo.svg`, then re-render the PNG sizes
  (logo, `favicon-*`, `apple-touch-icon-180`, `android-*`) from it at their
  existing pixel sizes and commit them. The 16–48 px favicons use a simplified
  variant (no rivets, thicker lines) so they stay legible.
- **Link preview:** edit `design/og-image.html`, render it at 1200x630 in a
  headless browser and save the screenshot over `app/assets/images/og-image.png`.

## Deploy

Deploys are **manual**: Heroku does not auto-deploy from GitHub. After a
change is merged to `master` and CI is green:

```sh
git push heroku master:main
```

The `heroku` git remote is `https://git.heroku.com/smart-tinmen-website.git`.
Until you run that push, the live site keeps serving the previous release.

The household app's morning reminder runs inside the web process. To switch it
off without a deploy: `heroku config:set HOUSEHOLD_REMINDERS=off`.

## License

TODO: choose a license. Until then, no license is granted: the code and the
Smart Tinmen name, logo and content are © Smart Tinmen, all rights reserved.
