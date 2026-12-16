require "test_helper"

class PagesControllerTest < ActionDispatch::IntegrationTest
  test "should get home" do
    get root_url
    assert_response :success
  end

  test "home shows every section, the real projects and both founders" do
    get root_url
    %w[work field-lab services process team contact].each do |id|
      assert_select "section##{id}"
    end
    assert_select ".st-project", 6
    assert_select ".st-project h3", text: "Pangolin detection from the air"
    assert_select ".st-person h3", text: "Harold Loop"
    assert_select ".st-person h3", text: "Matthieu de Hemptinne"
    assert_select "a[href^='mailto:info@smarttinmen.com?']"
  end

  test "home copy keeps the decided promises and drops unreproduced figures" do
    get root_url
    assert_select "#contact small", text: /reply within one working day and suggest a short call/
    assert_select ".st-where", text: "Lilongwe Wildlife Trust · Malawi"
    assert_no_match(/Lilongwe Wildlife Centre|1–2 business days|0\.2°/, response.body)
    assert_select "#field-lab .st-lab-stats dt", text: "Area covered this pass"
    assert_select ".st-figure-line a[href='https://github.com/mat2m10/generate_aruco'] .st-sr", text: /on GitHub/
  end

  test "home carries the Q1 offer in the lede, services intro, title and description" do
    title = "Smart Tinmen · Sensing prototypes for farms, sea and nature"
    description = "Small studio for sensing prototypes on farms, at sea and in the wild: drones, camera rigs " \
                  "and the AI behind them, from a first field test to a working pilot."
    get root_url
    assert_select "title", title
    assert_select "meta[property='og:title'][content=?]", title
    assert_select "meta[name='twitter:title'][content=?]", title
    assert_select "meta[name='description'][content=?]", description
    assert_select "meta[property='og:description'][content=?]", description
    assert_select "link[rel='canonical'][href='https://smarttinmen.com/']"
    assert_select ".st-hero p.st-lede", text: /\A\s*We build sensing prototypes for work on farms, at sea and in the wild: underwater drones,\s+weeding robots, camera rigs and the AI that runs on them\. From a first field test to a working\s+pilot, one small team does the electronics, firmware, software and deployment\.\s*\z/
    assert_select "#services .st-sec-head p", text: /\ASmall, hands-on engagements that start with a short, paid first test\. /
    assert_select ".st-hero h1", text: "Robots and sensors that keep working outside the lab."
    assert_select ".st-hero .st-eyebrow", text: "Product prototyping studio · robotics · sensing · AI"
    assert_select ".st-hero .st-cta-row a", text: "Start a project"
    assert_select ".st-hero .st-cta-row a", text: "See the work"
  end

  test "canonical link is the page's own path on the public host, without the query string" do
    get root_url(ref: "x")
    assert_select "link[rel='canonical']", count: 1
    assert_select "link[rel='canonical'][href='https://smarttinmen.com/']"
    get privacy_url(ref: "x")
    assert_select "link[rel='canonical']", count: 1
    assert_select "link[rel='canonical'][href='https://smarttinmen.com/privacy']"
  end

  test "privacy keeps its own title and canonical link" do
    get privacy_url
    assert_select "link[rel='canonical'][href='https://smarttinmen.com/privacy']"
    assert_select "meta[property='og:title'][content='Privacy · Smart Tinmen']"
  end

  test "footer links the company LinkedIn page next to GitHub" do
    [ root_url, privacy_url ].each do |url|
      get url
      assert_select "footer.st-footer .st-footer-links a[href='https://www.linkedin.com/company/smart-tinmen']", text: /LinkedIn/
      assert_select "footer.st-footer .st-footer-links a[href='https://github.com/mat2m10']", text: /GitHub/
    end
  end

  test "home makes no third-party requests" do
    get root_url
    head = response.body[/<head>.*<\/head>/m]
    assert_no_match %r{fonts\.(googleapis|gstatic)\.com}, response.body
    # rel="canonical" names our own URL; browsers do not fetch it.
    assert_no_match %r{<(link|script)(?![^>]*rel="canonical")[^>]+(href|src)="https?://}i, head
    assert_select "link[rel='preload'][as='font'][crossorigin]", 2
  end

  test "contact mail link is prefilled and the copy result is announced" do
    get root_url
    link = css_select("#contact a.st-addr").first
    assert_includes link["href"], "subject=Project%20enquiry"
    assert_includes link["href"], "body=What%20we%20want%20to%20build%3A%0A%0A"
    assert_select "#contact [data-clipboard-target='status'][role='status']"
  end

  test "keyboard and screen-reader helpers are present" do
    get root_url
    assert_select "a.st-skip[href='#main']", text: "Skip to content"
    assert_select "main#main"
    assert_select ".st-brand img[alt='']"
    assert_select "#field-lab .st-sec-head p", text: /or use Sow 5 weeds/
  end

  test "field lab renders its canvases, controls, counters and honest caption" do
    get root_url
    assert_select "nav.st-nav a[href='#field-lab']", text: "Field Lab"
    assert_select "section#field-lab [data-controller='field-lab']" do
      assert_select "canvas[role='img'][aria-label]", 2
      assert_select "canvas[data-action='click->field-lab#sow']"
      [ "Sow 5 weeds", "Pause", "Step", "Reset" ].each do |label|
        assert_select "button[type='button']", text: label
      end
      assert_select "dd[data-field-lab-target='removed']", text: "0"
    end
    assert_select "section#field-lab .st-lab-note", text: /simulation.*not live footage.*not a real model/i
  end

  test "should get sitemap" do
    get sitemap_url
    assert_response :success
    assert_equal "application/xml", response.media_type
    assert_includes response.body, "<loc>#{root_url}</loc>"
    assert_includes response.body, "<loc>#{privacy_url}</loc>"
  end

  test "privacy page renders the statement, the legal details and links back home" do
    get privacy_url
    assert_response :success
    assert_select "title", "Privacy · Smart Tinmen"
    assert_select "main#main h1", "Privacy"
    [ "Who we are", "What this website collects", "When you email us", "How long we keep it",
      "Your rights", "Changes" ].each { |heading| assert_select "main h2", heading }
    assert_select "main p", text: /KVK 98039644, btw NL005305612B46/
    assert_select "main li", text: /Server logs.*IP address/
    assert_select "main li", text: /visit counter that cannot identify you.*do not store your IP address/
    assert_select "main li", text: /“Start a project” button, the email link and the “Copy address” button are used, and whether someone sowed a weed in the Field Lab \(counted at most once each time the page is loaded, so a reload counts again\)\./
    assert_select "main li", text: /keyed-hash\) form of your IP address in memory for a short time whenever one of these clicks is counted, including sowing a weed in the Field Lab\..*never written to disk/
    assert_select "main li", text: /blocks such requests from the page itself\./
    assert_select "main li", text: /Server logs.*any other service\..*network error report.*We do not receive them\./
    assert_select "main", text: /once per visit|counted button/, count: 0
    assert_select "main li", text: /Links to other sites\..*plain links/
    assert_select ".st-eyebrow", text: "Last updated: 16 December 2026"
    assert_select "main", text: /Smart-Tinmen/, count: 0
    assert_select "nav.st-nav a[href='/#contact']", text: "Contact"
  end

  test "footer carries the legal details, the town only and a Privacy link" do
    [ root_url, privacy_url ].each do |url|
      get url
      assert_select "footer.st-footer" do
        # The " · " separators come from CSS, so the markup holds the items only.
        assert_select ".st-legal span", count: 5
        assert_select ".st-legal", text: /© #{Time.current.year} Smart Tinmen\s+KVK 98039644\s+btw NL005305612B46\s+Sint Kruis, Netherlands\s+Privacy/
        assert_select ".st-legal", text: /·/, count: 0
        assert_select "a[href='/privacy']", text: "Privacy"
      end
    end
  end

  test "the footer Privacy link is marked as the current page only on /privacy" do
    get privacy_url
    assert_select "footer a[href='/privacy'][aria-current='page']", count: 1
    get root_url
    assert_select "footer a[href='/privacy']", count: 1
    assert_select "footer a[aria-current]", count: 0
  end

  test "link previews use the 1200x630 image" do
    get root_url
    assert_select "meta[property='og:image'][content*='og-image']"
    assert_select "meta[property='og:image:width'][content='1200']"
    assert_select "meta[name='twitter:card'][content='summary_large_image']"
  end

  test "the public pages set no cookie and render no CSRF token" do
    forgery = ActionController::Base.allow_forgery_protection
    ActionController::Base.allow_forgery_protection = true # as in production
    get root_url
    assert_response :success
    assert_nil response.headers["Set-Cookie"]
    assert_select "meta[name='csrf-token']", 0

    get sitemap_url
    assert_response :success
    assert_nil response.headers["Set-Cookie"]

    get privacy_url
    assert_response :success
    assert_nil response.headers["Set-Cookie"]
    assert_select "meta[name='csrf-token']", 0
  ensure
    ActionController::Base.allow_forgery_protection = forgery
  end

  test "the sitemap gets the self-only policy too" do
    get sitemap_url
    csp = response.headers["Content-Security-Policy"]
    assert_no_match(/googleapis|gstatic/, csp)
    assert_match(/font-src 'self'(;|$)/, csp)
  end

  test "the home page sends a self-only Content Security Policy with a script nonce" do
    get root_url
    assert_self_only_csp
  end

  test "the privacy page sends the same self-only Content Security Policy" do
    get privacy_url
    assert_self_only_csp
  end

  private

  def assert_self_only_csp
    csp = response.headers["Content-Security-Policy"]
    assert csp, "no Content-Security-Policy header"
    [ "default-src 'self'", "img-src 'self' data:", "connect-src 'self'", "object-src 'none'",
      "frame-ancestors 'none'", "base-uri 'self'", "form-action 'self'" ].each do |directive|
      assert_includes csp, directive
    end
    assert_no_match(/unsafe-inline|unsafe-eval/, csp)
    assert_no_match(/googleapis|gstatic/, csp)
    assert_match(/style-src 'self' 'nonce-[^']+'(;|$)/, csp)
    assert_match(/font-src 'self'(;|$)/, csp)

    nonce = csp[/script-src 'self' 'nonce-([^']+)'/, 1]
    assert nonce, "script-src has no nonce: #{csp}"
    assert_select "meta[name='csp-nonce'][content=?]", nonce
    assert_select "script[type='importmap'][nonce=?]", nonce
    assert_select "script[type='module'][nonce=?]", nonce
  end
end
