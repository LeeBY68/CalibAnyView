// Image carousels: each .result-carousel holds its slides in a JSON <script class="rc-data">.
document.querySelectorAll('.result-carousel').forEach(function (root) {
  var slides = JSON.parse(root.querySelector('.rc-data').textContent);
  var stage = root.querySelector('.rc-stage');
  var nameEl = root.querySelector('.rc-name');
  var countEl = root.querySelector('.rc-count');
  var dotsEl = root.querySelector('.rc-dots');
  var img = document.createElement('img');
  var cap = document.createElement('p');
  cap.className = 'rc-caption';
  stage.appendChild(img);
  stage.appendChild(cap);
  var cur = 0;

  slides.forEach(function (s, i) {
    var b = document.createElement('button');
    b.className = 'rc-dot';
    b.textContent = s.title;
    b.addEventListener('click', function () { show(i); });
    dotsEl.appendChild(b);
  });

  function show(i) {
    cur = (i + slides.length) % slides.length;
    var s = slides[cur];
    img.src = s.src;
    img.alt = s.title;
    nameEl.textContent = s.title;
    countEl.textContent = (cur + 1) + ' / ' + slides.length;
    cap.innerHTML = s.caption || '';
    cap.style.display = s.caption ? '' : 'none';
    dotsEl.querySelectorAll('.rc-dot').forEach(function (d, j) {
      d.classList.toggle('is-active', j === cur);
    });
    // Warm the cache for the neighbours so switching feels instant.
    [cur + 1, cur - 1].forEach(function (k) {
      new Image().src = slides[(k + slides.length) % slides.length].src;
    });
  }

  root.querySelector('.rc-prev').addEventListener('click', function () { show(cur - 1); });
  root.querySelector('.rc-next').addEventListener('click', function () { show(cur + 1); });
  show(0);
});
