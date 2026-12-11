require "tmpdir"

# Builds case-study YAML files in a temporary folder and points CaseStudy at it.
module CaseStudyHelper
  def valid_case_study(slug = "test-rig", **overrides)
    {
      "slug" => slug,
      "published" => true,
      "title" => "Test rig",
      "kicker" => "Studio build · test",
      "summary" => "A rig used only by the test suite.",
      "updated" => Date.new(2026, 12, 11),
      "card" => "photogrammetry",
      "sections" => [
        { "id" => "problem", "heading" => "The problem", "paragraphs" => [ "First paragraph.", "Second paragraph." ] },
        { "id" => "how", "heading" => "How it works", "steps" => [
          { "title" => "Open step", "text" => "In the public code.", "public" => true },
          { "title" => "Closed step", "text" => "Not in the public code.", "public" => false }
        ] }
      ],
      "repos" => [ { "name" => "test_repo", "url" => "https://github.com/example/test_repo", "does" => "Tests.", "lacks" => "Nothing." } ],
      "figures" => [],
      "images" => [],
      "cta" => { "heading" => "Need a rig?", "text" => "Tell us what you need." }
    }.merge(overrides.transform_keys(&:to_s))
  end

  def write_case_study(dir, data, filename: data["slug"])
    File.write(File.join(dir, "#{filename}.yml"), YAML.dump(data))
  end

  # Runs the block with CaseStudy reading only the given studies.
  def with_case_studies(*studies)
    Dir.mktmpdir("case_studies") do |dir|
      studies.each { |data| write_case_study(dir, data) }
      original = CaseStudy.dir
      CaseStudy.dir = dir
      yield dir
    ensure
      CaseStudy.dir = original
    end
  end
end
