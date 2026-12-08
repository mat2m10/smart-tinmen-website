require "application_system_test_case"

class FieldLabTest < ApplicationSystemTestCase
  test "field lab runs in the browser and responds to its controls" do
    visit root_url
    assert_selector "#field-lab [data-field-lab-ready]"
    within "#field-lab" do
      assert_text "An illustration"
      assert_selector "canvas[role='img']", count: 2

      click_on "Pause"
      assert_button "Play"
      assert_text "Paused."

      click_on "Step"
      assert_text(/Step: (weed detected|removing the weed|weed removed|driving|turning)/)

      click_on "Sow 5 weeds"
      assert_text "Sowed 5 weeds."

      click_on "Reset"
      assert_text "Field reset."
      assert_selector "dd[data-field-lab-target='removed']", text: "0"
    end
  end
end
