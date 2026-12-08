# The public site. It has no forms and no login, so it sets no cookie: the
# session is skipped and the layout renders no CSRF token.
class PagesController < ApplicationController
  include Sessionless

  # TODO remove after ST-19: the public layout still loads Google Fonts until
  # the self-hosted fonts are merged; then the app-wide 'self' is enough.
  content_security_policy do |policy|
    policy.style_src :self, "https://fonts.googleapis.com"
    policy.font_src :self, "https://fonts.gstatic.com"
  end

  # Crawlers, link previews, uptime checks and scripts: not counted as views.
  # The user agent is only read here, never stored.
  BOT_AGENT = /bot|crawl|spider|slurp|preview|facebookexternalhit|embedly|monitor|uptime|curl|wget|python|ruby|java|go-http|okhttp|axios|node-fetch|headless|lighthouse|pingdom/i
  LINKEDIN_HOST = /(\A|\.)(linkedin\.com|lnkd\.in)\z/i

  def home
    count_page_view
  end

  def sitemap
    expires_in 1.day, public: true
  end

  private

  # One page_view per human GET (not HEAD) of the home page, plus linkedin_referral when
  # the visit came from LinkedIn (the Referer host or ?utm_source=linkedin /
  # ?ref=linkedin on the link we post). Only the two counts are stored.
  def count_page_view
    return if request.head?
    return if request.user_agent.blank? || request.user_agent.match?(BOT_AGENT)
    return if prefetch?

    DailyCount.bump("page_view")
    DailyCount.bump("linkedin_referral") if from_linkedin?
  rescue ActiveRecord::ActiveRecordError => e
    # Counting must never take the home page down.
    Rails.logger.warn("counter: #{e.class}")
  end

  def prefetch?
    purpose = request.headers["Sec-Purpose"] || request.headers["X-Sec-Purpose"] || request.headers["Purpose"]
    purpose.to_s.include?("prefetch")
  end

  def from_linkedin?
    return true if [ params[:utm_source], params[:ref] ].any? { |v| v.to_s.casecmp?("linkedin") }

    host = URI.parse(request.referer.to_s).host
    host.present? && host.match?(LINKEDIN_HOST)
  rescue URI::InvalidURIError
    false
  end
end
