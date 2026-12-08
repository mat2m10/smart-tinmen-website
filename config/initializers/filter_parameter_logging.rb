# Be sure to restart your server when you modify this file.

# Configure parameters to be partially matched (e.g. passw matches password) and filtered from the log file.
# Use this to limit dissemination of sensitive information.
# See the ActiveSupport::ParameterFilter documentation for supported notations and behaviors.
Rails.application.config.filter_parameters += [
  :passw, :email, :secret, :token, :_key, :crypt, :salt, :certificate, :otp, :ssn, :cvv, :cvc
]

# The counter key (POST /count, ST-16): filtered so the request log never pairs
# a client address with what that client clicked. Exact match only, so params
# like "keys" (push subscriptions) or "monkey" are left alone.
Rails.application.config.filter_parameters << /\Akey\z/
