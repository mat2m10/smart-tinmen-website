require "application_system_test_case"

# Tests share one browser: see ChromeWildcardOriginReset.
class BrowserResetTest < ApplicationSystemTestCase
  test "what a test leaves in the browser is gone in the next one" do
    visit root_url
    page.execute_script("localStorage.setItem('left', 'yes'); document.cookie = 'left=yes'")
    assert_equal [ "yes", true ], left_behind

    Capybara.reset_sessions!
    visit root_url
    assert_equal [ nil, false ], left_behind
  end

  private

  def left_behind
    page.evaluate_script("[localStorage.getItem('left'), document.cookie.includes('left=yes')]")
  end
end
