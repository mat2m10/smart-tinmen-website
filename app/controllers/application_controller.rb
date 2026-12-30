class ApplicationController < ActionController::Base
  UNSUPPORTED_BROWSER_PAGE = Rails.public_path.join("406-unsupported-browser.html")

  # Only allow modern browsers supporting webp images, web push, badges, import maps, CSS nesting, and CSS :has.
  allow_browser versions: :modern, block: :unsupported_browser

  private

  # The other error pages in public/ are sent by middleware, without a Content
  # Security Policy. This one is rendered by a controller, so it gets the
  # app-wide policy, which blocks its inline <style>: allow exactly that style
  # by its hash, on this response only.
  def unsupported_browser
    # Hash what the browser hashes: the style with LF line ends, also from a
    # Windows checkout.
    page = UNSUPPORTED_BROWSER_PAGE.read.gsub("\r\n", "\n")
    hashes = page.scan(%r{<style>(.*?)</style>}m).map { |(css)| "'sha256-#{Digest::SHA256.base64digest(css)}'" }
    policy = request.content_security_policy.clone
    policy.style_src :self, *hashes
    request.content_security_policy = policy

    render file: UNSUPPORTED_BROWSER_PAGE, layout: false, status: :not_acceptable
  end
end
