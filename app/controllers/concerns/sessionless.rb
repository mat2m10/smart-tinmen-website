# Public endpoints that must never set a cookie (ST-20 S7): skip the session.
module Sessionless
  extend ActiveSupport::Concern

  included do
    before_action :skip_session
  end

  private

  def skip_session
    request.session_options[:skip] = true
  end
end
