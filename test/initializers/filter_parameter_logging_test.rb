require "test_helper"

class FilterParameterLoggingTest < ActiveSupport::TestCase
  setup { @filter = ActiveSupport::ParameterFilter.new(Rails.application.config.filter_parameters) }

  test "the counter key is filtered from the logs" do
    assert_equal({ "key" => "[FILTERED]" }, @filter.filter("key" => "mail_link_click"))
  end

  test "only the exact key param is filtered, other params stay readable" do
    params = { "keys" => { "auth" => "a" }, "monkey" => "m", "title" => "t", "list" => { "name" => "n" } }
    assert_equal params, @filter.filter(params)
  end

  test "the existing filters still apply" do
    filtered = @filter.filter("email" => "a@example.com", "password" => "p", "api_key" => "k", "token" => "t")
    assert filtered.values.all?("[FILTERED]"), filtered.inspect
  end
end
