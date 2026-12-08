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

  test "home makes no third-party requests" do
    get root_url
    head = response.body[/<head>.*<\/head>/m]
    assert_no_match %r{fonts\.(googleapis|gstatic)\.com}, response.body
    assert_no_match %r{<(link|script)[^>]+(href|src)="https?://}i, head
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
  end

  test "link previews use the 1200x630 image" do
    get root_url
    assert_select "meta[property='og:image'][content*='og-image']"
    assert_select "meta[property='og:image:width'][content='1200']"
    assert_select "meta[name='twitter:card'][content='summary_large_image']"
  end
end
