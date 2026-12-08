require "application_system_test_case"

class ContactTest < ApplicationSystemTestCase
  test "copy address announces the result and resets the button" do
    visit root_url
    within "#contact" do
      click_on "Copy address"
      assert_selector "[data-clipboard-target='status']", text: /Address (copied|selected)/, visible: :all
      assert_button "Copy address", wait: 5
    end
  end
end
