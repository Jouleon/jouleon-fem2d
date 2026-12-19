# Licensing

Jouleon is dual-licensed.

Copyright (C) 2026 Lukas Riegler and the Jouleon contributors.

## 1. Open source: GNU AGPL v3 or later

Jouleon is free software: you can redistribute it and/or modify it under the terms of the
GNU Affero General Public License as published by the Free Software Foundation, either version 3
of the License, or (at your option) any later version, with the additional permission in
section 3 below. SPDX identifier: `AGPL-3.0-or-later`.

Jouleon is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without
even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU Affero General Public License in [LICENSE](LICENSE) for more details.

In short: you may use Jouleon for any purpose, including commercial work, at no cost. If you
distribute Jouleon or a modified version, or let others use a modified version over a network,
you must offer the complete corresponding source code under the same licence.

## 2. Commercial licence

If the AGPL does not fit your use, for example because you want to ship Jouleon or parts of it
(the Rust core, the field solver, the Python package) inside a closed-source product or service,
a commercial licence is available from the copyright holder. Contact: open an issue or a
discussion at <https://github.com/jouleon/jouleon> or write to the maintainer through the GitHub
profile <https://github.com/lki1354>.

The copyright holder can offer this licence because every contribution is made under the
[Contributor Licence Agreement](https://github.com/jouleon/jouleon/blob/main/CLA.md) (see [CONTRIBUTING.md](https://github.com/jouleon/jouleon/blob/main/CONTRIBUTING.md)).

## 3. Additional permission under GNU AGPL version 3 section 7

If you modify this Program, or any covered work, by linking or combining it with Google ML Kit
(including the GenAI Prompt API, Maven group `com.google.mlkit`), Google Play services or
Android AICore (or a modified version of those libraries), containing parts covered by the terms
of their proprietary licences, the licensors of this Program grant you additional permission to
convey the resulting work. Corresponding Source for a non-source form of such a combination
shall not include the source code for the parts of those libraries used as well as that of the
covered work.

Reason: the Android app uses Gemini Nano through Google's proprietary ML Kit GenAI SDK for its
on-device assistant. Without this permission, nobody but the copyright holder could
redistribute the Android build.

## 4. Name and logo

The licences above cover the source code and documentation. They do not grant any right to the
name "Jouleon" or the Jouleon logos; see [TRADEMARKS.md](https://github.com/jouleon/jouleon/blob/main/TRADEMARKS.md).

## 5. Third-party components

Third-party code and data keep their own licences. All linked Rust and Dart dependencies are
under permissive licences (MIT, Apache-2.0, BSD, ISC, Zlib, Unicode-3.0; enforced for Rust by
[deny.toml](deny.toml)). Notices of bundled native code and fonts ship with the app, see
[app/assets/licenses/README.md](https://github.com/jouleon/jouleon/blob/main/app/assets/licenses/README.md) and `app/assets/fonts/`.
Language models are not shipped with Jouleon; the recommended models are downloaded by the user
and keep their own licences.
