# Case-study pages /work/<slug> (ST-6).
Rails.application.configure do
  # Pages with `published: false` render in development and test, 404 in production.
  config.x.case_studies.show_unpublished = !Rails.env.production?

  # Part of each page's ETag, so every deploy is a new version even when the
  # YAML did not change. HEROKU_SLUG_COMMIT is set when dyno metadata is on;
  # otherwise the boot time, which also changes on every deploy.
  config.x.deploy_tag = ENV["HEROKU_SLUG_COMMIT"].presence || Time.now.to_i.to_s

  # Load and validate config/case_studies/*.yml at boot: a broken file fails the
  # boot (and CI), not a page in production.
  config.to_prepare { CaseStudy.all }
end
