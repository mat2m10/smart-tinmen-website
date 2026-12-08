# POST /count with {"key": "<one of DailyCount::CLIENT_KEYS>"} adds one to
# today's count for that key (ST-16). Same-origin only, rate-limited, sets no
# cookie and stores nothing about the visitor.
class CountsController < ApplicationController
  include Sessionless

  # The public pages carry no CSRF token (no session); the Origin check below
  # keeps other sites from posting here instead.
  skip_forgery_protection

  # Per-process memory store, so rate limiting works whatever the app cache is.
  # The key is a keyed hash of the client address, never the address itself,
  # and it expires with the window.
  RATE_LIMIT_STORE = ActiveSupport::Cache::MemoryStore.new(size: 4.megabytes)

  rate_limit to: 60, within: 1.minute, store: RATE_LIMIT_STORE,
             by: -> { OpenSSL::HMAC.hexdigest("SHA256", Rails.application.secret_key_base, request.remote_ip.to_s) }

  before_action :require_same_origin

  def create
    key = params[:key].to_s
    return head :unprocessable_content unless DailyCount::CLIENT_KEYS.include?(key)

    DailyCount.bump(key)
    head :no_content
  end

  private

  def require_same_origin
    head :forbidden unless request.origin.present? && request.origin == request.base_url
  end
end
