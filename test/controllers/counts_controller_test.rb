require "test_helper"

class CountsControllerTest < ActionDispatch::IntegrationTest
  ORIGIN = "http://www.example.com".freeze

  setup { CountsController::RATE_LIMIT_STORE.clear }

  def count(key, origin: ORIGIN, **headers)
    post count_url, params: { key: key }.to_json,
                    headers: { "Content-Type" => "application/json", "Origin" => origin }.merge(headers).compact
  end

  test "every client key adds one to today's count and answers 204" do
    DailyCount::CLIENT_KEYS.each do |key|
      count key
      assert_response :no_content
      assert_empty response.body
      count key
      assert_equal 2, DailyCount.find_by(day: Date.current, key: key).count
    end
  end

  test "a form-encoded body (sendBeacon with URLSearchParams) works too" do
    post count_url, params: { key: "copy_address_click" }, headers: { "Origin" => ORIGIN }
    assert_response :no_content
    assert_equal 1, DailyCount.find_by(key: "copy_address_click").count
  end

  test "keys outside the allowlist are refused and stored nowhere" do
    [ "page_view", "linkedin_referral", "nope", "", "start_project_click ", "<script>" ].each do |key|
      count key
      assert_response :unprocessable_content
    end
    post count_url, headers: { "Origin" => ORIGIN }
    assert_response :unprocessable_content
    assert_equal 0, DailyCount.count
  end

  test "only same-origin posts are counted" do
    count "mail_link_click", origin: "https://evil.example"
    assert_response :forbidden
    count "mail_link_click", origin: nil
    assert_response :forbidden
    assert_equal 0, DailyCount.count
  end

  test "it sets no cookie and needs no CSRF token" do
    forgery = ActionController::Base.allow_forgery_protection
    ActionController::Base.allow_forgery_protection = true # as in production
    count "start_project_click"
    assert_response :no_content
    assert_nil response.headers["Set-Cookie"]
  ensure
    ActionController::Base.allow_forgery_protection = forgery
  end

  test "it is rate-limited per client" do
    60.times { count "field_lab_sow" }
    assert_response :no_content
    count "field_lab_sow"
    assert_response :too_many_requests
    assert_equal 60, DailyCount.find_by(key: "field_lab_sow").count
  end

  test "the rate limit keys on a hash, never the client address" do
    count "field_lab_sow"
    keys = CountsController::RATE_LIMIT_STORE.instance_variable_get(:@data).keys
    assert_not_empty keys
    keys.each { |k| assert_no_match(/127\.0\.0\.1/, k) }
  end

  test "the rate-limit hash uses a purpose-derived key, not secret_key_base" do
    derived = CountsController.rate_limit_hmac_key
    assert_equal 32, derived.bytesize
    assert_not_equal Rails.application.secret_key_base, derived

    count "field_lab_sow"
    keys = CountsController::RATE_LIMIT_STORE.instance_variable_get(:@data).keys.join(" ")
    assert_includes keys, OpenSSL::HMAC.hexdigest("SHA256", derived, "127.0.0.1")
    assert_not_includes keys, OpenSSL::HMAC.hexdigest("SHA256", Rails.application.secret_key_base, "127.0.0.1")
  end

  test "contradicting address headers get a 400, not a 500, and count nothing" do
    [
      { "Forwarded" => "for=1.2.3.4", "X-Forwarded-For" => "5.6.7.8" },
      { "Forwarded" => "for=1.2.3.4", "Client-Ip" => "5.6.7.8" }
    ].each do |headers|
      count "field_lab_sow", **headers
      assert_response :bad_request
    end
    assert_equal 0, DailyCount.count
    assert_empty CountsController::RATE_LIMIT_STORE.instance_variable_get(:@data)
  end

  test "spoofing headers do not get around the rate limit" do
    60.times { count "field_lab_sow" }
    count "field_lab_sow", "Forwarded" => "for=1.2.3.4", "X-Forwarded-For" => "5.6.7.8"
    assert_response :bad_request
    count "field_lab_sow"
    assert_response :too_many_requests
    assert_equal 60, DailyCount.find_by(key: "field_lab_sow").count
  end
end
