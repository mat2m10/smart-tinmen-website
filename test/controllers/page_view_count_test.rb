require "test_helper"

class PageViewCountTest < ActionDispatch::IntegrationTest
  BROWSER = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0 Safari/537.36".freeze

  def views(key = "page_view")
    DailyCount.find_by(day: Date.current, key: key)&.count.to_i
  end

  test "a browser visit to the home page counts one page view and sets no cookie" do
    get root_url, headers: { "User-Agent" => BROWSER }
    assert_response :success
    assert_equal 1, views
    assert_equal 0, views("linkedin_referral")
    assert_nil response.headers["Set-Cookie"]
  end

  test "bots, previews, prefetches and HEAD requests are not counted" do
    [ "Googlebot/2.1 (+http://www.google.com/bot.html)", "LinkedInBot/1.0", "curl/8.5.0", "" ].each do |agent|
      get root_url, headers: { "User-Agent" => agent }
      assert_response :success
    end
    get root_url, headers: { "User-Agent" => BROWSER, "Sec-Purpose" => "prefetch" }
    head root_url, headers: { "User-Agent" => BROWSER }
    assert_equal 0, DailyCount.count
  end

  test "a visit from LinkedIn also counts a linkedin_referral, and nothing else is kept" do
    get root_url, headers: { "User-Agent" => BROWSER, "Referer" => "https://www.linkedin.com/feed/" }
    get root_url, headers: { "User-Agent" => BROWSER, "Referer" => "https://lnkd.in/abc" }
    get root_url(utm_source: "linkedin"), headers: { "User-Agent" => BROWSER }
    get root_url, headers: { "User-Agent" => BROWSER, "Referer" => "https://notlinkedin.com.example/" }
    assert_equal 4, views
    assert_equal 3, views("linkedin_referral")
    assert_equal %w[linkedin_referral page_view], DailyCount.pluck(:key).sort
  end

  test "the privacy page is not counted" do
    get privacy_url, headers: { "User-Agent" => BROWSER, "Referer" => "https://www.linkedin.com/feed/" }
    assert_response :success
    assert_equal 0, DailyCount.count
  end

  test "the sitemap is not counted" do
    get sitemap_url, headers: { "User-Agent" => BROWSER }
    assert_equal 0, DailyCount.count
  end
end
