# The public site. It has no forms and no login, so it sets no cookie: the
# session is skipped and the layout renders no CSRF token. Its fonts are
# self-hosted, so the app-wide Content Security Policy ('self' only) applies.
class PagesController < ApplicationController
  before_action :skip_session

  def home
  end

  def sitemap
    expires_in 1.day, public: true
  end

  private

  def skip_session
    request.session_options[:skip] = true
  end
end
