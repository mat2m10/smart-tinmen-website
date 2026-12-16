require "test_helper"

# ST-26: contradicting client address headers made request.remote_ip raise in
# the request logger, so every path answered 500.
class RejectConflictingClientIpTest < ActionDispatch::IntegrationTest
  SPOOFED = { "Forwarded" => "for=1.2.3.4", "X-Forwarded-For" => "5.6.7.8" }.freeze

  test "it sits after RemoteIp and before the request logger" do
    stack = Rails.application.middleware.map(&:klass)
    at = stack.index(RejectConflictingClientIp)
    assert at, "middleware not installed"
    assert_operator stack.index(ActionDispatch::RemoteIp), :<, at
    assert_operator at, :<, stack.index(Rails::Rack::Logger)
  end

  test "contradicting address headers get a plain 400 on any path" do
    [ root_path, "/work/nope", "/household" ].each do |path|
      get path, headers: SPOOFED
      assert_response :bad_request, path
      assert_equal "Bad Request\n", response.body
      assert_nil response.headers["Set-Cookie"]
    end
  end

  test "Client-Ip that disagrees with Forwarded is refused too" do
    get root_path, headers: { "Forwarded" => "for=1.2.3.4", "Client-Ip" => "5.6.7.8" }
    assert_response :bad_request
  end

  test "requests whose address headers agree are served as before" do
    get root_path, headers: { "X-Forwarded-For" => "5.6.7.8" }
    assert_response :success
    get root_path, headers: { "Forwarded" => "for=1.2.3.4", "X-Forwarded-For" => "1.2.3.4" }
    assert_response :success
  end
end
