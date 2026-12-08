# Everything under /household needs a signed-in household member and stays out of search engines.
class Household::BaseController < ApplicationController
  layout "household"

  # On top of the app-wide policy (config/initializers/content_security_policy.rb):
  # the layout loads Nunito and the Material Symbols icons from Google Fonts,
  # member colours are set in style attributes, and photo, avatar and
  # voice-note previews are shown from blob: URLs before upload.
  content_security_policy do |policy|
    policy.style_src :self, "https://fonts.googleapis.com"
    policy.font_src :self, "https://fonts.gstatic.com"
    policy.style_src_attr :unsafe_inline
    policy.img_src :self, :data, :blob
    policy.media_src :self, :blob
  end
  before_action :keep_out_of_search
  before_action :require_household_user
  helper_method :current_user

  private

  def current_user
    return @current_user if defined?(@current_user)

    user = User.find_by(id: session[:household_user_id])
    @current_user = user if user&.home_id
  end

  def require_household_user
    redirect_to household_login_path unless current_user
  end

  def keep_out_of_search
    response.headers["X-Robots-Tag"] = "noindex, nofollow"
  end
end
