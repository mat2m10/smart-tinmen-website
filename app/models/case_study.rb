# A case-study page at /work/<slug> (ST-6). Content lives in
# config/case_studies/<slug>.yml: plain text only, no HTML, links only in
# structured fields. Files are loaded and validated once per process (and
# again in development when a file changes), so a broken file fails the boot
# and CI instead of a page in production. No table, no migration.
class CaseStudy
  class InvalidFile < StandardError; end
  class NotFound < StandardError; end

  DIR = Rails.root.join("config/case_studies")
  IMAGES_DIR = Rails.root.join("app/assets/images")
  SLUG = /[a-z0-9]+(?:-[a-z0-9]+)*/
  SLUG_ONLY = /\A#{SLUG}\z/
  CLAIM_ID = /\AC\d+\z/
  # The project cards in app/views/pages/_work.html.erb, in page order. A page
  # names the card that links to it.
  CARDS = %w[underwater-maintenance weeding-robots photogrammetry miniature-tracking pangolin nexus].freeze

  # Ids that app/views/work/show.html.erb already puts on the page. A section
  # with the same id would break in-page links and aria-labelledby. The
  # template also gives every section heading the id "<section id>-heading", so
  # section ids may not end in that suffix either.
  RESERVED_IDS = %w[main case-study-title figures open-source contact].freeze
  HEADING_SUFFIX = "-heading"

  REQUIRED = %w[slug published title kicker summary updated card sections repos figures images cta].freeze
  OPTIONAL = %w[aliases].freeze
  SECTION_KEYS = %w[id heading paragraphs steps].freeze
  STEP_KEYS = %w[title text public].freeze
  REPO_KEYS = %w[name url does lacks].freeze
  FIGURE_KEYS = %w[value label source_claim].freeze
  IMAGE_KEYS = %w[asset alt width height].freeze
  CTA_KEYS = %w[heading text].freeze

  Section = Data.define(:id, :heading, :paragraphs, :steps)
  Step = Data.define(:title, :text, :public) { alias_method :public?, :public }
  Repo = Data.define(:name, :url, :does, :lacks)
  Figure = Data.define(:value, :label, :source_claim)
  Image = Data.define(:asset, :alt, :width, :height)
  Cta = Data.define(:heading, :text)

  attr_reader :slug, :title, :kicker, :summary, :updated, :card, :aliases,
              :sections, :repos, :figures, :images, :cta, :digest

  class << self
    def all
      load_all[:studies]
    end

    def published
      all.select(&:published?)
    end

    # The page for a slug, or for an old slug listed in a page's aliases.
    def find_by_slug(slug)
      studies = load_all
      studies[:by_slug][slug] || studies[:by_alias][slug]
    end

    def for_card(card)
      all.find { |study| study.card == card }
    end

    # Reads and checks every file in dir. Raises InvalidFile with the file
    # name and the problem.
    def load_dir(dir)
      studies = Dir[File.join(dir, "*.yml")].sort.map { |path| from_file(path) }
      index(studies)
    end

    def from_file(path)
      raw = File.read(path)
      data = YAML.safe_load(raw, permitted_classes: [ Date ], filename: path)
      new(data, filename: File.basename(path, ".yml"), digest: Digest::SHA256.hexdigest(raw))
    rescue Psych::Exception => e
      raise InvalidFile, "#{File.basename(path)}: #{e.message}"
    end

    # Tests point the loader at a temporary folder.
    def dir
      @dir || DIR
    end

    def dir=(path)
      @dir = path
      @loaded = nil
    end

    private

    def load_all
      key = Rails.application.config.enable_reloading ? fingerprint : :static
      return @loaded[:value] if @loaded && @loaded[:key] == key

      @loaded = { key: key, value: load_dir(dir) }
      @loaded[:value]
    end

    def fingerprint
      Dir[File.join(dir, "*.yml")].sort.map { |path| [ path, File.mtime(path) ] }
    end

    def index(studies)
      by_slug = studies.index_by(&:slug)
      by_alias = {}
      studies.each do |study|
        study.aliases.each do |old|
          if by_slug.key?(old) || by_alias.key?(old)
            raise InvalidFile, "#{study.slug}.yml: alias #{old.inspect} is already taken"
          end
          by_alias[old] = study
        end
      end
      cards = studies.map(&:card)
      duplicate = cards.find { |card| cards.count(card) > 1 }
      raise InvalidFile, "two pages name the card #{duplicate.inspect}" if duplicate

      { studies: studies.freeze, by_slug: by_slug.freeze, by_alias: by_alias.freeze }.freeze
    end
  end

  def initialize(data, filename:, digest:)
    @file = "#{filename}.yml"
    @digest = digest
    raise InvalidFile, "#{@file}: not a mapping" unless data.is_a?(Hash)

    check_keys(data, REQUIRED, OPTIONAL, "top level")
    @slug = text(data, "slug")
    fail!("slug #{@slug.inspect} must be lowercase-kebab") unless @slug.match?(SLUG_ONLY)
    fail!("slug #{@slug.inspect} must match the file name") unless @slug == filename

    fail!("published must be true or false") unless [ true, false ].include?(data["published"])
    @published = data["published"]
    @title = text(data, "title")
    @kicker = text(data, "kicker")
    @summary = text(data, "summary")
    fail!("updated must be a date (YYYY-MM-DD)") unless data["updated"].instance_of?(Date)
    @updated = data["updated"]
    @card = text(data, "card")
    fail!("card #{@card.inspect} is not one of #{CARDS.join(', ')}") unless CARDS.include?(@card)

    @aliases = list(data, "aliases", required: false).map do |old|
      fail!("alias #{old.inspect} must be a lowercase-kebab slug") unless old.is_a?(String) && old.match?(SLUG_ONLY)
      fail!("alias #{old.inspect} is the page's own slug") if old == @slug
      old.freeze
    end.freeze

    @sections = list(data, "sections").map { |s| build_section(s) }.freeze
    fail!("sections must not be empty") if @sections.empty?
    ids = @sections.map(&:id)
    fail!("section ids must be unique") unless ids.uniq.size == ids.size

    @repos = list(data, "repos").map { |r| build_repo(r) }.freeze
    @figures = list(data, "figures").map { |f| build_figure(f) }.freeze
    @images = list(data, "images").map { |i| build_image(i) }.freeze

    cta = data["cta"]
    fail!("cta must be a mapping") unless cta.is_a?(Hash)
    check_keys(cta, CTA_KEYS, [], "cta")
    @cta = Cta.new(heading: text(cta, "heading", "cta"), text: text(cta, "text", "cta"))
    freeze
  end

  def published?
    @published
  end

  def to_param
    slug
  end

  private

  def fail!(message)
    raise InvalidFile, "#{@file}: #{message}"
  end

  def check_keys(hash, required, optional, where)
    missing = required - hash.keys
    unknown = hash.keys - required - optional
    fail!("#{where}: missing #{missing.join(', ')}") if missing.any?
    fail!("#{where}: unknown #{unknown.map(&:to_s).join(', ')}") if unknown.any?
  end

  # Plain text: present, a string, and no markup (views escape it anyway; this
  # keeps HTML out of the content files so nobody expects it to render).
  def text(hash, key, where = "top level")
    value = hash[key]
    fail!("#{where}: #{key} must be non-empty text") unless value.is_a?(String) && value.strip.present?
    fail!("#{where}: #{key} must be plain text, no HTML") if value.match?(%r{</?[a-z!]}i)
    value.freeze
  end

  def list(hash, key, required: true)
    value = hash[key]
    return [] if value.nil? && !required
    fail!("#{key} must be a list") unless value.is_a?(Array)
    value
  end

  def build_section(data)
    fail!("each section must be a mapping") unless data.is_a?(Hash)
    check_keys(data, %w[id heading], %w[paragraphs steps], "section")
    id = text(data, "id", "section")
    fail!("section id #{id.inspect} must be lowercase-kebab") unless id.match?(SLUG_ONLY)
    fail!("section id #{id.inspect} is reserved, the page template uses it (reserved: #{RESERVED_IDS.join(', ')})") if RESERVED_IDS.include?(id)
    fail!("section id #{id.inspect} must not end in #{HEADING_SUFFIX}, the page template uses that for headings") if id.end_with?(HEADING_SUFFIX)
    where = "section #{id}"
    paragraphs = list(data, "paragraphs", required: false).map { |p| text({ "p" => p }, "p", where) }
    steps = list(data, "steps", required: false).map { |s| build_step(s, where) }
    fail!("#{where}: needs paragraphs or steps") if paragraphs.empty? && steps.empty?
    Section.new(id: id, heading: text(data, "heading", where), paragraphs: paragraphs.freeze, steps: steps.freeze)
  end

  def build_step(data, where)
    fail!("#{where}: each step must be a mapping") unless data.is_a?(Hash)
    check_keys(data, STEP_KEYS, [], "#{where} step")
    fail!("#{where}: step public must be true or false") unless [ true, false ].include?(data["public"])
    Step.new(title: text(data, "title", where), text: text(data, "text", where), public: data["public"])
  end

  def build_repo(data)
    fail!("each repo must be a mapping") unless data.is_a?(Hash)
    check_keys(data, REPO_KEYS, [], "repo")
    url = text(data, "url", "repo")
    fail!("repo url #{url.inspect} must be an https:// link") unless https?(url)
    Repo.new(name: text(data, "name", "repo"), url: url, does: text(data, "does", "repo"), lacks: text(data, "lacks", "repo"))
  end

  # No number on a page without a verified source: every figure names a claim id.
  def build_figure(data)
    fail!("each figure must be a mapping") unless data.is_a?(Hash)
    check_keys(data, FIGURE_KEYS, [], "figure")
    claim = text(data, "source_claim", "figure")
    fail!("figure source_claim #{claim.inspect} must be a claim id like C12") unless claim.match?(CLAIM_ID)
    Figure.new(value: text(data, "value", "figure"), label: text(data, "label", "figure"), source_claim: claim)
  end

  def build_image(data)
    fail!("each image must be a mapping") unless data.is_a?(Hash)
    check_keys(data, IMAGE_KEYS, [], "image")
    asset = text(data, "asset", "image")
    fail!("image #{asset.inspect} must be a relative path") if asset.start_with?("/") || asset.include?("..")
    fail!("image #{asset.inspect} not found in app/assets/images") unless IMAGES_DIR.join(asset).file?
    %w[width height].each do |dim|
      fail!("image #{asset}: #{dim} must be a positive integer") unless data[dim].is_a?(Integer) && data[dim].positive?
    end
    Image.new(asset: asset, alt: text(data, "alt", "image #{asset}"), width: data["width"], height: data["height"])
  end

  def https?(url)
    uri = URI.parse(url)
    uri.is_a?(URI::HTTPS) && uri.host.present?
  rescue URI::InvalidURIError
    false
  end
end
