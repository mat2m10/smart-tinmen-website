require "test_helper"

class WorkControllerTest < ActionDispatch::IntegrationTest
  include CaseStudyHelper

  test "routes lowercase-kebab slugs only, without a format" do
    assert_recognizes({ controller: "work", action: "show", slug: "photogrammetry-turntable" }, "/work/photogrammetry-turntable")
    [ "/work/Bad_Slug", "/work/x.json", "/work/-x", "/work/a--b", "/work" ].each do |path|
      assert_raises(ActionController::RoutingError, path) { Rails.application.routes.recognize_path(path) }
    end
    get "/work/..%2Fsecrets"
    assert_response :not_found
  end

  test "a published page renders with one h1, a section per block and its meta tags" do
    with_case_studies(valid_case_study) do
      get work_url("test-rig")
      assert_response :success
      assert_select "h1", count: 1, text: "Test rig"
      assert_select "main section h2", text: "The problem"
      assert_select "main section h2", text: "How it works"
      assert_select "main section h2", text: "What is public"
      assert_select ".st-case-spec dt", text: "Public code"
      # The headings give the structure: only the closing block is a named region.
      assert_select "main section[aria-labelledby]", count: 1
      assert_select "main section#contact[aria-labelledby='contact-heading']", count: 1
      assert_select "main section#how ol li h3", count: 2
      assert_select "main section#how .st-case-private", count: 1, text: "Not in the public code."
      assert_select "main a[href='https://github.com/example/test_repo']"
      assert_select "main time[datetime='2026-12-11']", text: "11 December 2026"
      assert_select "title", "Test rig · Smart Tinmen"
      assert_select "meta[name='description'][content='A rig used only by the test suite.']"
      assert_select "link[rel='canonical'][href='https://smarttinmen.com/work/test-rig']"
      assert_select "main img", 0
    end
  end

  test "text from the YAML is escaped" do
    with_case_studies(valid_case_study("test-rig", title: "Rigs & tests > 1")) do
      get work_url("test-rig")
      assert_includes response.body, "Rigs &amp; tests &gt; 1"
    end
  end

  test "figures render only with their claim, and images with their alt text" do
    data = valid_case_study("test-rig",
      figures: [ { "value" => "36", "label" => "Viewpoints", "source_claim" => "C20" } ],
      images: [ { "asset" => "logo-128.png", "alt" => "The logo", "width" => 128, "height" => 128 } ])
    with_case_studies(data) do
      get work_url("test-rig")
      assert_select "dl.st-case-figures dd", text: "36"
      assert_select "main img[alt='The logo'][width='128'][height='128']"
    end
  end

  test "each real page renders in test with one h1 and alt text on every image" do
    CaseStudy.all.each do |study|
      get work_url(study)
      assert_response :success
      assert_select "h1", count: 1, text: study.title
      assert_select "main section h2", minimum: study.sections.size
      assert_select "main img:not([alt])", 0
    end
  end

  test "every id the template adds itself is reserved, so no section can reuse it" do
    data = valid_case_study("test-rig", figures: [ { "value" => "36", "label" => "Viewpoints", "source_claim" => "C20" } ])
    with_case_studies(data) do
      get work_url("test-rig")
      ids = css_select("[id]").map { |node| node["id"] }
      assert_equal ids.uniq, ids
      own = ids - CaseStudy.find_by_slug("test-rig").sections.map(&:id)
      own.reject! { |id| id.end_with?(CaseStudy::HEADING_SUFFIX) }
      assert_equal CaseStudy::RESERVED_IDS.sort, own.sort, "update CaseStudy::RESERVED_IDS when the template's ids change"
    end
  end

  test "an unknown slug is a 404" do
    with_case_studies(valid_case_study) do
      get work_url("no-such-page")
      assert_response :not_found
    end
  end

  test "an unpublished page renders in development and test but 404s in production" do
    with_case_studies(valid_case_study("draft-rig", published: false)) do
      get work_url("draft-rig")
      assert_response :success

      with_show_unpublished(false) do
        get work_url("draft-rig")
        assert_response :not_found
      end
    end
  end

  test "an old slug answers 301 to the current one" do
    with_case_studies(valid_case_study("test-rig", aliases: [ "old-rig" ])) do
      get work_url("old-rig")
      assert_redirected_to work_url("test-rig")
      assert_response :moved_permanently
    end
  end

  test "the page sets no cookie and sends the self-only policy with nonces" do
    forgery = ActionController::Base.allow_forgery_protection
    ActionController::Base.allow_forgery_protection = true # as in production
    with_case_studies(valid_case_study) do
      get work_url("test-rig")
      assert_response :success
      assert_nil response.headers["Set-Cookie"]
      assert_select "meta[name='csrf-token']", 0

      csp = response.headers["Content-Security-Policy"]
      assert_includes csp, "default-src 'self'"
      assert_no_match(/unsafe-inline|unsafe-eval|googleapis|gstatic/, csp)
      nonce = csp[/script-src 'self' 'nonce-([^']+)'/, 1]
      assert nonce
      css_select("script").each { |script| assert_equal nonce, script["nonce"], "script without the nonce" }
      assert_no_match(/<[a-z][^>]*\sstyle=/i, response.body)
    end
  ensure
    ActionController::Base.allow_forgery_protection = forgery
  end

  test "the page is publicly cacheable for an hour and answers 304 to a matching ETag" do
    with_case_studies(valid_case_study) do
      get work_url("test-rig")
      assert_response :success
      etag = response.headers["ETag"]
      assert etag
      assert_includes response.headers["Cache-Control"], "max-age=3600"
      assert_includes response.headers["Cache-Control"], "public"
      # No Last-Modified: it would not change on a deploy (see WorkController).
      assert_nil response.headers["Last-Modified"]

      get work_url("test-rig"), headers: { "If-Modified-Since" => 1.day.from_now.httpdate }
      assert_response :success

      get work_url("test-rig"), headers: { "If-None-Match" => etag }
      assert_response :not_modified
      # A 304 must not carry a new CSP nonce that would not match the cached page.
      assert_nil response.headers["Content-Security-Policy"]
    end
  end

  test "a new deploy changes the ETag" do
    with_case_studies(valid_case_study) do
      get work_url("test-rig")
      first = response.headers["ETag"]
      original = Rails.application.config.x.deploy_tag
      Rails.application.config.x.deploy_tag = "another-deploy"
      get work_url("test-rig")
      assert_not_equal first, response.headers["ETag"]
    ensure
      Rails.application.config.x.deploy_tag = original
    end
  end

  test "viewing a page counts nothing yet" do
    with_case_studies(valid_case_study) do
      get work_url("test-rig"), headers: { "User-Agent" => "Mozilla/5.0 Chrome/140.0" }
      assert_equal 0, DailyCount.count
    end
  end

  test "the sitemap lists published pages only" do
    with_case_studies(valid_case_study("test-rig"), valid_case_study("draft-rig", published: false, card: "pangolin")) do
      get sitemap_url
      assert_response :success
      assert_includes response.body, "<loc>#{work_url('test-rig')}</loc>"
      assert_includes response.body, "<lastmod>2026-12-11</lastmod>"
      assert_not_includes response.body, "draft-rig"
    end
  end

  test "a home-page card links to its page only when the page is published" do
    with_case_studies(valid_case_study("test-rig"), valid_case_study("draft-rig", published: false, card: "pangolin")) do
      get root_url
      assert_response :success
      assert_select "#work a[href='/work/test-rig']", count: 1, text: /Read the case study/
      assert_select "#work a[href='/work/test-rig'] .st-sr", text: ": Test rig"
      assert_select "#work a[href^='/work/']", count: 1
      assert_not_includes response.body, "draft-rig"
    end
  end

  test "the real home page links the published case studies and not the draft" do
    get root_url
    assert_select "#work a[href='/work/photogrammetry-turntable']", count: 1, text: /Read the case study/
    assert_select "#work a[href='/work/6dof-miniature-tracking']", count: 1, text: /Read the case study/
    assert_select "a[href^='/work/']", 2
    assert_not_includes response.body, "pangolin-detection"
  end

  test "the real sitemap lists the published case studies and not the draft" do
    get sitemap_url
    assert_includes response.body, "<loc>#{work_url('photogrammetry-turntable')}</loc>"
    assert_includes response.body, "<loc>#{work_url('6dof-miniature-tracking')}</loc>"
    assert_not_includes response.body, "pangolin-detection"
  end

  test "the real published pages render with show_unpublished off and the draft 404s" do
    with_show_unpublished(false) do
      %w[photogrammetry-turntable 6dof-miniature-tracking].each do |slug|
        get work_url(slug)
        assert_response :success
      end
      get work_url("pangolin-detection")
      assert_response :not_found
    end
  end

  private

  def with_show_unpublished(value)
    settings = Rails.application.config.x.case_studies
    original = settings.show_unpublished
    settings.show_unpublished = value
    yield
  ensure
    settings.show_unpublished = original
  end
end
