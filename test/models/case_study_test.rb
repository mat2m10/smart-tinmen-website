require "test_helper"

class CaseStudyTest < ActiveSupport::TestCase
  include CaseStudyHelper

  test "every case study in config/case_studies loads and validates" do
    studies = CaseStudy.load_dir(CaseStudy::DIR)[:studies]
    assert_equal %w[6dof-miniature-tracking pangolin-detection photogrammetry-turntable], studies.map(&:slug)
    studies.each do |study|
      assert_includes CaseStudy::CARDS, study.card
      assert study.figures.all? { |f| f.source_claim.match?(CaseStudy::CLAIM_ID) }
    end
  end

  test "only the signed-off pages are published; pangolin stays a draft" do
    published = CaseStudy.load_dir(CaseStudy::DIR)[:studies].select(&:published?).map(&:slug)
    assert_equal %w[6dof-miniature-tracking photogrammetry-turntable], published
  end

  test "a valid file loads into frozen plain-text fields" do
    with_case_studies(valid_case_study) do
      study = CaseStudy.find_by_slug("test-rig")
      assert study.published?
      assert_equal Date.new(2026, 12, 11), study.updated
      assert_equal [ "problem", "how" ], study.sections.map(&:id)
      assert_equal [ true, false ], study.sections.last.steps.map(&:public?)
      assert study.frozen?
      assert study.title.frozen?
      assert_equal study, CaseStudy.for_card("photogrammetry")
      assert_equal 64, study.digest.length
    end
  end

  test "rejects a missing key" do
    assert_invalid(/missing summary/) { |d| d.delete("summary") }
  end

  test "rejects an unknown key, at the top level and inside a section" do
    assert_invalid(/unknown body/) { |d| d["body"] = "x" }
    assert_invalid(/section: unknown html/) { |d| d["sections"][0]["html"] = "x" }
  end

  test "rejects a bad slug, or one that does not match the file name" do
    assert_invalid(/lowercase-kebab/, filename: "Bad_Slug") { |d| d["slug"] = "Bad_Slug" }
    assert_invalid(/match the file name/, filename: "other-name") { |d| d }
  end

  test "rejects a section id the page template already uses" do
    CaseStudy::RESERVED_IDS.each do |id|
      assert_invalid(/\Atest-rig\.yml: section id "#{id}" is reserved/) { |d| d["sections"][0]["id"] = id }
    end
    assert_invalid(/section id "how-heading" must not end in -heading/) { |d| d["sections"][0]["id"] = "how-heading" }
  end

  test "reserved ids match the fixed ids in the page template" do
    template = Rails.root.join("app/views/work/show.html.erb").read
    fixed = template.scan(/\bid="([a-z0-9-]+)"/).flatten.uniq
    fixed.reject! { |id| id.end_with?(CaseStudy::HEADING_SUFFIX) }
    assert_equal fixed.sort, CaseStudy::RESERVED_IDS.sort
  end

  test "accepts a section id that only contains a reserved one" do
    data = valid_case_study
    data["sections"][0]["id"] = "main-figures"
    with_case_studies(data) { assert_equal "main-figures", CaseStudy.find_by_slug("test-rig").sections.first.id }
  end

  test "rejects a link that is not https" do
    assert_invalid(/must be an https:\/\/ link/) { |d| d["repos"][0]["url"] = "http://github.com/example/x" }
    assert_invalid(/must be an https:\/\/ link/) { |d| d["repos"][0]["url"] = "javascript:alert(1)" }
  end

  test "rejects a figure without a claim id" do
    assert_invalid(/figure: missing source_claim/) { |d| d["figures"] = [ { "value" => "36", "label" => "views" } ] }
    assert_invalid(/must be a claim id/) { |d| d["figures"] = [ { "value" => "36", "label" => "views", "source_claim" => "trust me" } ] }
  end

  test "accepts a figure with a claim id" do
    data = valid_case_study("test-rig", figures: [ { "value" => "36", "label" => "views", "source_claim" => "C20" } ])
    with_case_studies(data) { assert_equal "C20", CaseStudy.find_by_slug("test-rig").figures.first.source_claim }
  end

  test "rejects an image without alt text or a file" do
    image = { "asset" => "logo-128.png", "width" => 128, "height" => 128 }
    assert_invalid(/image: missing alt/) { |d| d["images"] = [ image ] }
    assert_invalid(/alt must be non-empty/) { |d| d["images"] = [ image.merge("alt" => " ") ] }
    assert_invalid(/not found in app\/assets\/images/) { |d| d["images"] = [ image.merge("asset" => "nope.png", "alt" => "A") ] }
    assert_invalid(/relative path/) { |d| d["images"] = [ image.merge("asset" => "../../config/master.key", "alt" => "A") ] }
  end

  test "accepts an image that exists and has alt text" do
    data = valid_case_study("test-rig", images: [ { "asset" => "logo-128.png", "alt" => "Logo", "width" => 128, "height" => 128 } ])
    with_case_studies(data) { assert_equal "Logo", CaseStudy.find_by_slug("test-rig").images.first.alt }
  end

  test "rejects HTML in text, a non-boolean published flag and an unknown card" do
    assert_invalid(/plain text, no HTML/) { |d| d["summary"] = "A <b>bold</b> claim." }
    assert_invalid(/published must be true or false/) { |d| d["published"] = "yes" }
    assert_invalid(/card "nope" is not one of/) { |d| d["card"] = "nope" }
    assert_invalid(/updated must be a date/) { |d| d["updated"] = "soon" }
    assert_invalid(/needs paragraphs or steps/) { |d| d["sections"][0].delete("paragraphs") }
  end

  test "rejects a file that is not safe YAML" do
    Dir.mktmpdir do |dir|
      File.write(File.join(dir, "test-rig.yml"), "--- !ruby/object:Object {}\n")
      assert_raises(CaseStudy::InvalidFile) { CaseStudy.load_dir(dir) }
    end
  end

  test "aliases point old slugs at the page and may not collide" do
    with_case_studies(valid_case_study("test-rig", aliases: [ "old-rig" ])) do
      assert_equal "test-rig", CaseStudy.find_by_slug("old-rig").slug
    end
    Dir.mktmpdir do |dir|
      write_case_study(dir, valid_case_study("test-rig", aliases: [ "other-rig" ]))
      write_case_study(dir, valid_case_study("other-rig", card: "pangolin"))
      assert_raises(CaseStudy::InvalidFile) { CaseStudy.load_dir(dir) }
    end
  end

  test "two pages may not claim the same card" do
    Dir.mktmpdir do |dir|
      write_case_study(dir, valid_case_study("test-rig"))
      write_case_study(dir, valid_case_study("other-rig"))
      error = assert_raises(CaseStudy::InvalidFile) { CaseStudy.load_dir(dir) }
      assert_match(/card "photogrammetry"/, error.message)
    end
  end

  test "published lists only published pages" do
    with_case_studies(valid_case_study("test-rig"), valid_case_study("draft-rig", published: false, card: "pangolin")) do
      assert_equal [ "test-rig" ], CaseStudy.published.map(&:slug)
      assert_equal 2, CaseStudy.all.size
    end
  end

  private

  def assert_invalid(message, filename: nil)
    data = valid_case_study
    yield data
    Dir.mktmpdir do |dir|
      write_case_study(dir, data, filename: filename || data["slug"] || "test-rig")
      error = assert_raises(CaseStudy::InvalidFile) { CaseStudy.load_dir(dir) }
      assert_match message, error.message
    end
  end
end
