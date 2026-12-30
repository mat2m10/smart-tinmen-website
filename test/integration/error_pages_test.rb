require "test_helper"

# The static error pages in public/ (ST-27), requested the way production
# serves them: errors are not shown to the visitor but rendered from the file.
class ErrorPagesTest < ActionDispatch::IntegrationTest
  include CaseStudyHelper

  PAGES = %w[400 404 406-unsupported-browser 422 500].freeze
  OLD_BROWSER = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/80.0.3987.100 Safari/537.36"

  # Like production: an error page for every error, without the debug view.
  setup do
    @env_config = Rails.application.env_config.slice("action_dispatch.show_exceptions", "action_dispatch.show_detailed_exceptions")
    Rails.application.env_config.merge!("action_dispatch.show_exceptions" => :all, "action_dispatch.show_detailed_exceptions" => false)
  end

  teardown { Rails.application.env_config.merge!(@env_config) }

  test "an unknown path answers 404 with the branded page" do
    [ "/nope", "/a/b/nope" ].each do |path|
      get path
      assert_error_page :not_found, "This page isn't here"
      assert_select "a.button[href='/']", text: "Go to the home page"
    end
  end

  test "an unpublished case study answers the same 404 as an unknown one" do
    settings = Rails.application.config.x.case_studies
    original = settings.show_unpublished
    settings.show_unpublished = false
    study = CaseStudy.all.find { |s| !s.published? }
    skip "every case study is published" unless study

    get "/work/no-such-study"
    unknown = response.body
    get "/work/#{study.slug}"
    assert_error_page :not_found, "This page isn't here"
    assert_equal unknown, response.body
  ensure
    settings.show_unpublished = original
  end

  test "a request that cannot be read answers 400 with its page" do
    get "/privacy?a=%ff"
    assert_error_page :bad_request, "We couldn't read that request"
  end

  test "a form without a valid token answers 422 with its page" do
    original = ActionController::Base.allow_forgery_protection
    ActionController::Base.allow_forgery_protection = true
    delete "/household/logout"
    assert_error_page :unprocessable_content, "That didn't go through"
  ensure
    ActionController::Base.allow_forgery_protection = original
  end

  test "a crash answers 500 with its page" do
    with_case_studies(valid_case_study("test-rig", title: "")) do # raises CaseStudy::InvalidFile
      get "/work/test-rig"
    end
    assert_error_page :internal_server_error, "Something broke on our side"
    assert_not_includes response.body, "test-rig"
  end

  # This one is rendered by a controller, so the Content Security Policy
  # applies: it must allow the page's own <style>, and nothing more.
  test "an old browser gets 406 with a page whose style the policy allows" do
    [ "/", "/household/login", "/household" ].each do |path|
      get path, headers: { "User-Agent" => OLD_BROWSER }
      assert_error_page :not_acceptable, "Your browser is too old for this site"
      css = response.body.gsub("\r\n", "\n")[%r{<style>(.*?)</style>}m, 1]
      style_src = response.headers["Content-Security-Policy"][/style-src [^;]*/]
      assert_includes style_src, "'sha256-#{Digest::SHA256.base64digest(css)}'"
      assert_not_includes style_src, "unsafe-inline"
    end

    get root_path
    assert_response :success
    assert_not_includes response.headers["Content-Security-Policy"], "sha256-"
  end

  test "every page stands on its own: one shared inline style, no script, no request" do
    styles = PAGES.map do |name|
      html = Rails.public_path.join("#{name}.html").read
      page = Nokogiri::HTML5(html)
      assert_equal "en", page.at("html")["lang"], name
      assert_equal 1, page.css("h1").size, name
      assert_match(/ · Smart Tinmen\z/, page.at("title").text, name)
      assert_equal "noindex, nofollow", page.at("meta[name=robots]")["content"], name
      assert_empty page.css("script, img, iframe, object, embed, [src], [style]"), name
      assert_equal 1, page.css("link").size, name
      assert page.at("link[rel=icon]")["href"].start_with?("data:"), name
      assert_empty page.css("a").map { |a| a["href"] } - [ "/", "/#work", "/#contact", "mailto:info@smarttinmen.com" ], name
      css = page.css("style").map(&:text)
      assert_equal 1, css.size, name
      assert_no_match(/url\(|@import/, css.first, name)
      css.first
    end
    assert_equal 1, styles.uniq.size, "the five pages must share the same style"
  end

  private

  def assert_error_page(status, heading)
    assert_response status
    assert_equal "text/html", response.media_type
    assert_select "h1", count: 1, text: heading
  end
end
