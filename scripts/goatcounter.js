/* global hexo */
// GoatCounter analytics (https://www.goatcounter.com): cookie-free page-view counts.
// Set `goatcounter: <your-code>` in _config.yml; leave it empty to turn analytics off.
'use strict';

hexo.extend.injector.register('body_end', () => {
  const code = hexo.config.goatcounter;
  if (!code || hexo.env.cmd === 'server') return '';  // skip local previews
  return `<script data-goatcounter="https://${code}.goatcounter.com/count" async src="//gc.zgo.at/count.js"></script>`;
});
