require_relative "boot"

require "rails/all"
require_relative "../lib/middleware/reject_conflicting_client_ip"

# Require the gems listed in Gemfile, including any gems
# you've limited to :test, :development, or :production.
Bundler.require(*Rails.groups)

module SmartTinmenWebsite
  class Application < Rails::Application
    # Initialize configuration defaults for originally generated Rails version.
    config.load_defaults 8.1

    # Lets config/locales/en.yml leave the field name out of an error message.
    config.active_model.i18n_customize_full_message = true

    # The site uses no Active Storage uploads, so no image variants are generated.
    config.active_storage.variant_processor = :disabled

    # Please, add to the `ignore` list any other `lib` subdirectories that do
    # not contain `.rb` files, or that should not be reloaded or eager loaded.
    # Common ones are `templates`, `generators`, or `middleware`, for example.
    config.autoload_lib(ignore: %w[assets middleware tasks])

    # Configuration for the application, engines, and railties goes here.
    #
    # These settings can be overridden in specific environments using the files
    # in config/environments, which are processed later.
    #
    # The household lives in the Netherlands: "today" and due times follow Amsterdam.
    config.time_zone = "Amsterdam"

    # Contradicting client address headers get a 400 instead of a 500 (ST-26).
    # Must run after ActionDispatch::RemoteIp and before the request logger.
    config.middleware.insert_before Rails::Rack::Logger, RejectConflictingClientIp
    # config.eager_load_paths << Rails.root.join("extras")
  end
end
