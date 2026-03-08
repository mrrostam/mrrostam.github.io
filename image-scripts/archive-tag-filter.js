// Inject tag filter bar on archive + tag cloud widget in sidebar
hexo.extend.filter.register('after_generate', function() {
  const tagMap = {};
  hexo.locals.get('posts').forEach(post => {
    if (post.tags) {
      post.tags.forEach(tag => {
        if (!tagMap[tag.name]) tagMap[tag.name] = [];
        tagMap[tag.name].push(post.slug);
      });
    }
  });

  const tagJSON = JSON.stringify(tagMap);

  const script = `
<script>
(function() {
  var tagMap = ${tagJSON};
  var tags = Object.keys(tagMap).sort();
  if (!tags.length) return;

  // --- Sidebar tag cloud (all pages) ---
  var sidebar = document.querySelector('.column-right');
  if (sidebar) {
    var widget = document.createElement('div');
    widget.className = 'card widget';
    widget.innerHTML = '<div class="card-content"><div class="menu"><h3 class="menu-label">Tags</h3>'
      + '<div style="display:flex;flex-wrap:wrap;gap:4px;">'
      + tags.map(function(t) {
          return '<a class="tag is-light" href="/tags/' + t + '/">' + t + ' <sup>' + tagMap[t].length + '</sup></a>';
        }).join('')
      + '</div></div></div>';
    sidebar.appendChild(widget);
  }

  // --- Archive filter bar (archive pages only) ---
  if (!location.pathname.startsWith('/archives')) return;
  var bar = document.createElement('div');
  bar.style.cssText = 'display:flex;flex-wrap:wrap;gap:6px;margin-bottom:1rem;';
  var allBtn = document.createElement('a');
  allBtn.textContent = 'All';
  allBtn.className = 'tag is-primary';
  allBtn.href = 'javascript:;';
  allBtn.onclick = function() { filter(null); };
  bar.appendChild(allBtn);
  tags.forEach(function(t) {
    var btn = document.createElement('a');
    btn.textContent = t + ' (' + tagMap[t].length + ')';
    btn.className = 'tag is-light';
    btn.href = 'javascript:;';
    btn.onclick = function() { filter(t); };
    bar.appendChild(btn);
  });
  var firstCard = document.querySelector('.column-main .card');
  if (firstCard) firstCard.parentNode.insertBefore(bar, firstCard);

  function filter(tag) {
    bar.querySelectorAll('a').forEach(function(b) { b.className = 'tag is-light'; });
    if (!tag) allBtn.className = 'tag is-primary';
    else bar.querySelectorAll('a').forEach(function(b) { if (b.textContent.startsWith(tag + ' ')) b.className = 'tag is-primary'; });
    var slugs = tag ? tagMap[tag] : null;
    document.querySelectorAll('.column-main .card').forEach(function(card) {
      card.querySelectorAll('article.media').forEach(function(a) {
        var link = a.querySelector('a');
        if (!link) return;
        var href = link.getAttribute('href') || '';
        a.style.display = (!slugs || slugs.some(function(s) { return href.indexOf(s) !== -1; })) ? '' : 'none';
      });
      card.style.display = (!tag || card.querySelectorAll('article.media:not([style*="display: none"])').length) ? '' : 'none';
    });
  }
})();
</script>`;

  const route = hexo.route;
  route.list().filter(p => p.endsWith('index.html')).forEach(path => {
    const stream = route.get(path);
    let html = '';
    stream.on('data', chunk => html += chunk);
    stream.on('end', () => {
      route.set(path, html.replace('</body>', script + '</body>'));
    });
  });
});
