# The public site. It has no forms and no login, so it sets no cookie: the
# session is skipped and the layout renders no CSRF token.
class PagesController < ApplicationController
  before_action :skip_session

  # TODO remove after ST-19: the public layout still loads Google Fonts until
  # the self-hosted fonts are merged; then the app-wide 'self' is enough.
  content_security_policy do |policy|
    policy.style_src :self, "https://fonts.googleapis.com"
    policy.font_src :self, "https://fonts.gstatic.com"
  end

  def home
  end

  def privacy
  end

  def sitemap
    expires_in 1.day, public: true
  end

  private

  def skip_session
    request.session_options[:skip] = true
  end
end
