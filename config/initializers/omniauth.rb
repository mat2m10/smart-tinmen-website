# Google sign-in for the household app. Credentials come from Heroku config vars.
Rails.application.config.middleware.use OmniAuth::Builder do
  provider :google_oauth2, ENV["GOOGLE_CLIENT_ID"], ENV["GOOGLE_CLIENT_SECRET"],
    scope: "email,profile", prompt: "select_account"
end

# The addresses this site is served from (see `heroku domains`); add a new
# domain here before using it. Sign-in works on these only. In development and
# tests also on this machine, including the host name Rails' tests use.
hosts = %w[smarttinmen.com www.smarttinmen.com smart-tinmen-website-a91f0eccd293.herokuapp.com]
hosts += %w[localhost 127.0.0.1 [::1] www.example.com] if Rails.env.local?
OmniAuth.config.allowed_hosts = hosts.freeze

OmniAuth.config.allowed_request_methods = [ :post ]
OmniAuth.config.on_failure = proc { |env| OmniAuth::FailureEndpoint.new(env).redirect_to_failure }
