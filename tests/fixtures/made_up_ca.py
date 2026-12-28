"""Certificates for tests, made on the spot: an authority of one's own, and servers and clients that it vouches for."""
from __future__ import annotations

import datetime
import ssl
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

NAME = "models.example.test"


class MadeUpCa:
    def __init__(self, folder: Path, name: str = "A made-up authority") -> None:
        self._folder, self._key = folder, ec.generate_private_key(ec.SECP256R1())
        self._name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, name)])
        self.certificate = self._sign(self._name, self._key.public_key(), (-1, 30), [
            (x509.BasicConstraints(ca=True, path_length=None), True),
            (x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True, content_commitment=False, key_encipherment=False,
                           data_encipherment=False, key_agreement=False, encipher_only=False, decipher_only=False), True),
        ])
        self.pem = self.certificate.public_bytes(serialization.Encoding.PEM)
        self.der = self.certificate.public_bytes(serialization.Encoding.DER)
        self.file = str(self._write("ca.pem", self.pem))

    def _write(self, name: str, data: bytes) -> Path:
        self._folder.mkdir(parents=True, exist_ok=True)
        path = self._folder / name
        path.write_bytes(data)
        return path

    def _sign(self, subject: x509.Name, public_key, days: tuple[int, int], extensions) -> x509.Certificate:
        now = datetime.datetime.now(datetime.timezone.utc)
        found = (x509.CertificateBuilder().subject_name(subject).issuer_name(self._name).public_key(public_key)
                 .serial_number(x509.random_serial_number()).not_valid_before(now + datetime.timedelta(days[0]))
                 .not_valid_after(now + datetime.timedelta(days[1]))
                 .add_extension(x509.SubjectKeyIdentifier.from_public_key(public_key), False)
                 .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(self._key.public_key()), False))
        for extension, critical in extensions:
            found = found.add_extension(extension, critical)
        return found.sign(self._key, hashes.SHA256())

    def server(self, name: str = NAME, days: tuple[int, int] = (-1, 30)) -> ssl.SSLContext:
        """What a server needs to be ``name``, from ``days[0]`` to ``days[1]`` from now."""
        certificate, key = self._leaf(name, days, x509.ExtendedKeyUsageOID.SERVER_AUTH)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(self._write("server.pem", certificate + key))
        return context

    def client(self, name: str = "a-client", days: tuple[int, int] = (-1, 30), password: bytes = b"") -> tuple[str, str]:
        """The files of a client certificate and of its key."""
        certificate, key = self._leaf(name, days, x509.ExtendedKeyUsageOID.CLIENT_AUTH, password)
        return str(self._write(f"{name}.pem", certificate)), str(self._write(f"{name}.key", key))

    def _leaf(self, name: str, days: tuple[int, int], use: x509.ObjectIdentifier, password: bytes = b"") -> tuple[bytes, bytes]:
        key = ec.generate_private_key(ec.SECP256R1())
        certificate = self._sign(x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, name)]), key.public_key(), days, [
            (x509.BasicConstraints(ca=False, path_length=None), True), (x509.SubjectAlternativeName([x509.DNSName(name)]), False),
            (x509.ExtendedKeyUsage([use]), False),
        ])
        how = serialization.BestAvailableEncryption(password) if password else serialization.NoEncryption()
        return (certificate.public_bytes(serialization.Encoding.PEM),
                key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, how))
