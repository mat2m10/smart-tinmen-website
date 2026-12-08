# Be sure to restart your server when you modify this file.

# Content Security Policy for the whole app: only our own origin may supply
# scripts, styles, images, fonts and connections. Controllers widen it where
# they need to: Household::BaseController (Google Fonts, style attributes,
# blob: previews) and the household sign-in and invite pages (Google sign-in).
# The public site (PagesController) uses the app-wide policy as is.
# See https://guides.rubyonrails.org/security.html#content-security-policy-header

Rails.application.configure do
  config.content_security_policy do |policy|
    policy.default_src     :self
    policy.script_src      :self
    policy.style_src       :self
    policy.font_src        :self
    policy.img_src         :self, :data
    policy.connect_src     :self
    policy.object_src      :none
    policy.frame_ancestors :none
    policy.base_uri        :self
    policy.form_action     :self
  end

  # Nonces for the importmap and module scripts (javascript_importmap_tags adds
  # them) and for the <style> Turbo inserts for its progress bar (it reads the
  # nonce from csp_meta_tag). Once the household app has a session cookie the
  # nonce is the session id, so it stays the same across Turbo visits and the
  # importmap (data-turbo-track="reload") does not force a full reload. Public
  # pages skip the session (no cookie), and a first visit has no session id
  # yet: both get a fresh random nonce (never an empty one).
  config.content_security_policy_nonce_generator = lambda do |request|
    session_id = request.session.id.to_s unless request.session_options[:skip]
    session_id.presence || SecureRandom.base64(16)
  end
  config.content_security_policy_nonce_directives = %w[script-src style-src]
end
