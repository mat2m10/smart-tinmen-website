ENV["RAILS_ENV"] ||= "test"
require_relative "../config/environment"
require "rails/test_help"
require_relative "support/case_study_helper"

# Compile the assets once, in this process, before parallelize forks the
# workers. They inherit the compiled assets and the precompiled list in
# memory instead of all filling the shared Sprockets cache (tmp/cache/assets)
# at the same time. On a cold cache that race made the first run fail with
# "Asset ... was not declared to be precompiled" and ENOENT on *.cache files
# (worst on WSL's /mnt/c, where replacing a cache file is not atomic).
Rails.application.precompiled_assets if Rails.application.config.assets.compile

module ActiveSupport
  class TestCase
    # Run tests in parallel with specified workers
    parallelize(workers: :number_of_processors)

    # Setup all fixtures in test/fixtures/*.yml for all tests in alphabetical order.
    fixtures :all

    # Add more helper methods to be used by all tests here...
  end
end
